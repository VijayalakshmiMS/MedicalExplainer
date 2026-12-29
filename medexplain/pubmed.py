"""PubMed client: search for papers, download their abstracts, and drop retracted ones."""
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests

from . import config

log = logging.getLogger(__name__)

REVIEW_FILTER = "(systematic review[pt] OR meta-analysis[pt] OR practice guideline[pt])"

# Strongest design first: (PubMed tag, label shown to the user, level from 1 to 5).
STUDY_TYPES = [
    ("Practice Guideline", "Clinical guideline", 5), ("Guideline", "Clinical guideline", 5),
    ("Meta-Analysis", "Meta-analysis", 5), ("Systematic Review", "Systematic review", 5),
    ("Randomized Controlled Trial", "Randomised trial", 4),
    ("Clinical Trial", "Clinical trial", 3), ("Observational Study", "Observational study", 3),
    ("Review", "Review article", 2), ("Case Reports", "Case report", 1),
]


class PubMedError(RuntimeError):
    """PubMed could not be reached or returned an error."""


_lock = threading.Lock()
_last_call = 0.0


def _get(endpoint: str, params: dict) -> requests.Response:
    """One polite request: rate limited, with retries when PubMed is busy."""
    global _last_call
    params = {"db": "pubmed", **params, "tool": config.NCBI_TOOL}
    # Only send optional values that are set. An empty api_key makes PubMed reject the request.
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY
    if config.NCBI_EMAIL:
        params["email"] = config.NCBI_EMAIL

    for attempt in range(4):
        with _lock:                      # PubMed allows 3 requests a second, 10 with a key
            gap = 0.11 if config.NCBI_API_KEY else 0.36
            time.sleep(max(0.0, _last_call + gap - time.monotonic()))
            _last_call = time.monotonic()
        try:
            response = requests.get(f"{config.EUTILS}/{endpoint}", params=params, timeout=20)
        except requests.RequestException as error:
            log.warning("PubMed attempt %d failed: %s", attempt + 1, type(error).__name__)
            response = None
        if response is not None:
            if response.ok:
                return response
            if response.status_code != 429 and response.status_code < 500:
                # Deliberately leaves out the URL, which may contain the API key.
                raise PubMedError(f"PubMed rejected the request (HTTP {response.status_code}).")
            log.warning("PubMed attempt %d failed: HTTP %d", attempt + 1, response.status_code)
        time.sleep(attempt + 1)
    raise PubMedError("PubMed is not responding.")


def _search_ids(term: str, limit: int) -> list[str]:
    response = _get("esearch.fcgi", {
        "term": f"({term}) AND hasabstract", "retmax": limit, "retmode": "json", "sort": "relevance"})
    return response.json().get("esearchresult", {}).get("idlist", [])


def search(term: str) -> dict:
    """Search twice, for high-quality reviews and for any study, then merge the results."""
    with ThreadPoolExecutor(2) as pool:
        reviews = pool.submit(_search_ids, f"({term}) AND {REVIEW_FILTER}", config.REVIEW_RESULTS)
        general = pool.submit(_search_ids, term, config.GENERAL_RESULTS)
        ids = list(dict.fromkeys(reviews.result() + general.result()))
    if not ids:
        return {"papers": [], "retracted": 0}
    papers = parse(_get("efetch.fcgi", {"id": ",".join(ids), "retmode": "xml"}).content)
    return {"papers": [p for p in papers if not p["retracted"] and p["sections"]],
            "retracted": sum(p["retracted"] for p in papers)}


def _text(node) -> str:
    # itertext keeps words inside nested tags such as <i>; findtext would cut the title short.
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def parse(xml: bytes) -> list[dict]:
    papers = []
    for node in ET.fromstring(xml).findall(".//PubmedArticle"):
        article = node.find(".//Article")
        if article is None:
            continue
        pmid = node.findtext(".//MedlineCitation/PMID", "")
        types = {_text(t) for t in article.findall(".//PublicationType")}
        label, level = next(((name, rank) for tag, name, rank in STUDY_TYPES if tag in types),
                            ("Journal article", 2))
        date = " ".join(_text(d) for d in article.findall(".//PubDate"))
        year = re.search(r"(19|20)\d{2}", date)
        authors = [a.findtext("LastName") or a.findtext("CollectiveName") or ""
                   for a in article.findall(".//AuthorList/Author")]
        authors = [a for a in authors if a]
        sections = [{"label": (s.get("Label") or "").capitalize(), "text": _text(s)}
                    for s in article.findall("./Abstract/AbstractText")]
        title = _text(article.find("ArticleTitle"))
        if title.strip("[].").lower() in ("", "not available"):     # no English title on record
            title = _text(article.find("VernacularTitle")) or "Untitled paper"
        papers.append({
            "pmid": pmid,
            "title": title.rstrip("."),
            "journal": article.findtext(".//Journal/ISOAbbreviation")
                       or article.findtext(".//Journal/Title", ""),
            "year": year.group() if year else "",
            "authors": authors[0] + (" et al." if len(authors) > 1 else "") if authors else "",
            "study_type": label,
            "level": level,
            "retracted": "Retracted Publication" in types,
            "sections": [s for s in sections if s["text"]],
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return papers
