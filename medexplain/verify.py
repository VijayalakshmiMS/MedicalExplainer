"""Fact check: does the cited paper really say this?"""
import re

from . import config, llm, models, prompts
from .text import numbers, sentences


def _windows(text: str) -> list[str]:
    """Runs of 1, 2 and 4 sentences: short evidence scores best, but some claims need more."""
    parts = sentences(text)
    runs = [" ".join(parts[i:i + size]) for size in (1, 2, 4) for i in range(max(1, len(parts) - size + 1))]
    return list(dict.fromkeys(runs))


def check(claims: list[dict], sources: list[dict]) -> list[dict]:
    """Add a status, score, reason and best evidence quote to each claim."""
    by_number = {s["n"]: s for s in sources}
    pairs, owners = [], []
    for i, claim in enumerate(claims):
        # Small models sometimes forget the citation. Then look for support in every source.
        for n in claim["cites"] or by_number:
            for passage in by_number[n]["passages"]:
                for window in _windows(passage["text"]):
                    # The title tells the checker what "it" and "this disease" refer to.
                    pairs.append((f"{by_number[n]['title']}. {window}", claim["text"]))
                    owners.append((i, n, window))
    scores = models.entailment(pairs)

    checked = []
    for i, claim in enumerate(claims):
        results = [(yes, no, n, window)
                   for (owner, n, window), (yes, no) in zip(owners, scores) if owner == i]
        # The best window wins; on a near tie prefer the shorter quote.
        yes, _, n, window = max(results, key=lambda r: (round(r[0], 2), -len(r[3])))
        contradiction = max(r[1] for r in results)
        if not claim["cites"]:
            if yes < config.SUPPORTED:
                checked.append({**claim, "status": "unsupported", "score": round(yes, 2),
                                "reason": "It had no citation, and no source clearly says this.",
                                "evidence": None})
                continue
            claim = {**claim, "cites": [n]}
        cited_text = " ".join(text for c in claim["cites"] for text in
                              [by_number[c]["title"]] + [p["text"] for p in by_number[c]["passages"]])
        invented = numbers(claim["text"]) - numbers(cited_text)

        if invented:
            status = "unsupported"
            reason = f"The figure {', '.join(sorted(invented))} is not in the cited source."
        elif yes >= config.SUPPORTED:
            status, reason = "supported", "The cited source says this."
        elif yes >= config.PARTIAL:
            status, reason = "partial", "The cited source supports this only in part."
        elif contradiction > 0.9:
            status, reason = "unsupported", "The cited source may contradict this."
        else:
            status, reason = "unsupported", "The cited source does not clearly say this."
        checked.append({**claim, "status": status, "score": round(yes, 2), "reason": reason,
                        "invented": bool(invented), "evidence": {"n": n, "quote": window}})
    return checked


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def _find_quote(quote: str, claim: dict, by_number: dict[int, dict]) -> dict | None:
    """The sentence in a cited source that holds this quote, or None if the quote was made up."""
    parts = [p for p in map(_plain, sentences(re.sub(r"\.\.\.|\u2026", ". ", quote))) if p]
    if len(" ".join(parts).split()) < 4:
        return None
    for n in claim["cites"]:
        texts = [p["text"] for p in by_number[n]["passages"]]
        everything = " ".join(_plain(t) for t in texts)
        if all(part in everything for part in parts):        # the quote may span a few sentences
            windows = [w for t in texts for w in _windows(t)]
            return next(({"n": n, "quote": w} for part in (" ".join(parts), *parts)
                         for w in windows if part in _plain(w)), None)
    return None


def second_opinion(checked: list[dict], sources: list[dict]) -> list[dict]:
    """The small checker misses two things: a claim that is broader than its source, and a true
    claim in very different words. A language model re-reads the evidence to catch both.

    It is not simply trusted: to overrule a rejection it must quote a line that really exists."""
    claims = [c for c in checked if c["cites"]]
    if not claims or config.llm_settings().provider == "local":   # too small for this job
        return checked
    try:
        verdicts = prompts.parse_review(llm.chat(prompts.REVIEW, prompts.review_input(claims, sources)))
    except llm.LLMUnavailable:
        return checked
    by_number = {s["n"]: s for s in sources}
    for i, claim in enumerate(claims, 1):
        if i not in verdicts:
            continue
        agrees, quote = verdicts[i]
        if not agrees:
            if claim["status"] != "unsupported":
                claim.update(status="unsupported", reason="It goes further than the cited source.")
            continue
        evidence = _find_quote(quote, claim, by_number)
        if claim["status"] == "supported" or not evidence or claim.get("invented"):
            continue
        claim.update(status="supported", evidence=evidence,
                     reason="A second check found the line that says this.")
    return checked


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def evidence_strength(claims: list[dict], sources: list[dict]) -> dict:
    """A simple, explainable rating, made of facts that the reader can check."""
    cited = {n for c in claims for n in c["cites"]}
    used = [s for s in sources if s["n"] in cited]
    strong = sum(s["level"] >= 5 for s in used)
    backed = sum(c["status"] == "supported" for c in claims)

    if len(used) >= 3 and strong and backed == len(claims):
        level = "Strong"
    elif len(used) >= 2 and backed / len(claims) >= 0.7:
        level = "Moderate"
    else:
        level = "Limited"
    reasons = [_count(len(used), "source cited", "sources cited"),
               _count(strong, "guideline or systematic review", "guidelines or systematic reviews")]
    if all(c["status"] == "quote" for c in claims):
        return {"level": "", "reasons": reasons}   # nobody weighed the quotes against each other
    return {"level": level, "reasons": reasons + [
        f"{backed} of {_count(len(claims), 'statement', 'statements')} fully backed"]}
