"""Splitting abstracts into sentences and passages, and finding the key words of a question."""
import re

_ABBREV = re.compile(r"\b(e\.g|i\.e|vs|et al|approx|Dr|Fig|No|ca|cf|Inc|St|U\.S|U\.K|[A-Z])\.$")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")

_STOPWORDS = set("""a about after all also am an and any are as at be because been before being best
between but by can cause caused causes could did do does doing explain for from get give had has have
having he help helps her his how i if in into is it its know like main make many me more most much my
need of on or our out over people please should she so some someone take taking than that the their them there
these they this to too up us use used using very was way we well were what when where which while who
why will with work works would you your tell safe define
definition meaning difference differences""".split())


def sentences(text: str) -> list[str]:
    parts: list[str] = []
    for piece in _SPLIT.split(" ".join(text.split())):
        if parts and _ABBREV.search(parts[-1]):
            parts[-1] += " " + piece     # it was an abbreviation, not the end of a sentence
        elif piece:
            parts.append(piece)
    return parts


def passages(sections: list[dict], max_words: int) -> list[dict]:
    """Group whole sentences into passages. Unlike fixed-size chunks, a sentence is never cut
    in half, and a passage never mixes two sections (such as METHODS and RESULTS)."""
    out: list[dict] = []
    for section in sections:
        current: list[str] = []
        fresh = 0                        # sentences not yet in an earlier passage
        for sentence in sentences(section["text"]):
            size = sum(len(s.split()) for s in current) + len(sentence.split())
            if fresh and size > max_words:
                out.append({"section": section["label"], "text": " ".join(current)})
                current, fresh = current[-1:], 0   # overlap by one sentence
            current.append(sentence)
            fresh += 1
        if fresh:
            out.append({"section": section["label"], "text": " ".join(current)})
    return out


def keywords(question: str) -> list[str]:
    text = re.sub(r"['’]s\b", "", question)
    seen: dict[str, str] = {}
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text):
        if word.lower() not in _STOPWORDS and len(word) > 1:
            seen.setdefault(word.lower(), word)
    return list(seen.values())


def numbers(text: str) -> set[str]:
    """Figures in a text, normalised so that '1,000' equals '1000' and '2.50' equals '2.5'."""
    found = set()
    text = re.sub(r"\btypes?\s+\d\b(?:\s+(?:and|or)\s+\d\b)?", "", text, flags=re.I)   # "type 2" is a name
    for raw in re.findall(r"(?<![A-Za-z\d])\d[\d,]*(?:[.·]\d+)?", text):
        value = raw.replace(",", "").replace("·", ".")
        found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found
