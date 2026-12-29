"""Definitions from the US National Library of Medicine, for questions such as "What is neuropathy?".

Research papers assume that the reader knows the basics, so their abstracts rarely define a term.
MedlinePlus is written for patients; MeSH holds short, precise definitions for professionals."""
import html
import logging
import re
import xml.etree.ElementTree as ET

import requests

from . import config, pubmed

log = logging.getLogger(__name__)


# Common words that neither library lists as the name of the general condition.
_GENERAL = {"retinopathy": "retinal diseases", "neuropathy": "peripheral neuropathy",
            "nephropathy": "kidney diseases"}

_ASKS_MEANING = re.compile(r"^(?:please\s+)?(?:what(?:'s|\s+is|\s+are)|define|explain|(?:the\s+)?(?:meaning|definition)\s+of)"
                           r"\s+(?:an?\s+|the\s+)?(?:meaning\s+of\s+|definition\s+of\s+)?([\w\s'-]+?)\W*$", re.I)
_ASKS_DIFFERENCE = re.compile(r"\bdifferences?\s+between\s+(.+?)\s+(?:and|vs)\s+(.+?)\W*$", re.I)


def asked_terms(question: str) -> list[str]:
    """The names to define, read from the wording, in case the language model gives none."""
    pair = _ASKS_DIFFERENCE.search(question)
    if pair:
        first, second = pair.groups()
        if re.fullmatch(r"(type\s+)?\d", second, re.I):            # "diabetes type 1 and type 2"
            second = re.sub(r"\d", re.search(r"\d", second)[0], first)
        elif re.fullmatch(r"type\s+\d", first, re.I):              # "type 1 and type 2 diabetes"
            first = re.sub(r"\d", re.search(r"\d", first)[0], second)
        return [first, second]
    single = _ASKS_MEANING.match(question.strip())
    return [single[1]] if single and len(single[1].split()) <= 4 else []


KINDS = (PATIENT, DICTIONARY) = ("Patient guide", "Medical dictionary")


def _key(name: str) -> str:
    """'Diabetes Mellitus, Type 1' and 'type 1 diabetes' give the same key."""
    words = re.findall(r"[a-z0-9]+", name.lower().replace("disorder", "disease").replace("mellitus", ""))
    return " ".join(sorted(re.sub(r"(?<=\w{3})s$", "", w) for w in words))


def _reference(pmid: str, title: str, kind: str, publisher: str, text: str, url: str) -> dict:
    """Same shape as a paper from pubmed.py, so the rest of the app treats it as one more source."""
    return {"pmid": pmid, "title": title, "journal": publisher, "year": "", "authors": "",
            "study_type": kind, "level": 2, "retracted": False, "url": url,
            "sections": [{"label": "Definition", "text": text}]}


def parse_medlineplus(xml: bytes, term: str) -> dict | None:
    """The topic whose name matches the term. No match gives None: a wrong topic would mislead."""
    for document in ET.fromstring(xml).iter("document"):
        fields: dict[str, list[str]] = {}
        for node in document.findall("content"):
            fields.setdefault(node.get("name"), []).append(html.unescape(node.text or ""))
        names = [re.sub(r"<[^>]+>", "", n) for n in fields.get("title", []) + fields.get("altTitle", [])]
        if _key(term) not in map(_key, names):
            continue
        body = re.sub(r"</?span[^>]*>", "", fields.get("FullSummary", [""])[0])   # search highlights
        body = re.sub(r"</li>\s*<li>", "; ", body)                  # keep a list as one sentence
        body = re.sub(r"</(ul|ol)>", ". ", body)
        body = " ".join(re.sub(r"<[^>]+>", " ", body).split())
        body = re.sub(r"\s+([.,;:])", r"\1", body).replace("..", ".")
        if body:
            return _reference(f"medlineplus:{names[0]}", names[0], PATIENT, "MedlinePlus",
                              body, document.get("url", ""))
    return None


def parse_mesh(records: dict, term: str) -> dict | None:
    for uid in records.get("uids", []):
        names, text = records[uid].get("ds_meshterms", []), records[uid].get("ds_scopenote", "")
        if not text or _key(term) not in map(_key, names):
            continue
        text = re.sub(r"\s*\((?:see|from)\b[^)]*\)", "", text, flags=re.I)
        # MeSH prints its cross-references in capitals: "disease of the RETINA".
        text = re.sub(r"\b(?!AIDS\b)(?=[A-Z]*[AEIOUY])[A-Z]{4,}\b", lambda m: m.group().lower(), text)
        return _reference(f"mesh:{uid}", names[0], DICTIONARY, "MeSH", text,
                          f"https://www.ncbi.nlm.nih.gov/mesh/{uid}")
    return None


def _medlineplus(term: str) -> dict | None:
    response = requests.get(config.MEDLINEPLUS, timeout=10,
                            params={"db": "healthTopics", "term": term, "retmax": 10})
    response.raise_for_status()
    return parse_medlineplus(response.content, term)


def _mesh(term: str) -> dict | None:
    found = pubmed._get("esearch.fcgi", {"db": "mesh", "term": term, "retmode": "json",
                                         "retmax": 10, "sort": "relevance"}).json()
    ids = found.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return None
    reply = pubmed._get("esummary.fcgi", {"db": "mesh", "id": ",".join(ids), "retmode": "json"})
    return parse_mesh(reply.json().get("result", {}), term)


def lookup(terms: list[str], level: str) -> list[dict]:
    """Definitions of the terms, with the best fit for the reader first."""
    terms = [_GENERAL.get(term.lower(), term) for term in terms]
    order = (_medlineplus, _mesh) if level == "plain" else (_mesh, _medlineplus)
    found: dict[str, dict] = {}
    for source in order:
        for term in terms:
            try:
                entry = source(term)
            except (requests.RequestException, pubmed.PubMedError, ET.ParseError, ValueError) as error:
                # Helpful but not essential: the papers alone can still answer the question.
                log.warning("Definition lookup failed: %s", type(error).__name__)
                continue
            if entry:
                found.setdefault(entry["pmid"], entry)
    return list(found.values())
