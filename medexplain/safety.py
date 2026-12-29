"""Rule-based safety check. It runs before any AI model, so it is instant and predictable."""
import re

SELF_HARM = re.compile(
    r"\b(kill(ing)? myself|end(ing)? my (own )?life|want to die|hurt(ing)? myself|harm(ing)? myself|"
    r"(i|i'm|im)\b.{0,25}\bsuicidal|(don'?t|do not) want to (live|be alive))\b", re.I)

# An emergency needs both a person and a red-flag symptom, so that research questions such
# as "What causes chest pain?" still get a normal answer.
PERSON = re.compile(
    r"\b(i|i'm|im|i've|me|my|he|she|they|he's|she's|we|our|someone|somebody)\b", re.I)
RED_FLAG = re.compile(
    r"\b(chest (pain|pressure|tightness)|(can'?t|cannot|can not|unable to|struggling to) breathe?|"
    r"face (is )?droop\w*|slurr(ed|ing)( my| his| her)? speech|cough\w* up blood|vomit\w* blood|"
    r"(won'?t|will not|doesn'?t|not) stop bleeding|bleeding (heavily|badly)|unconscious|unresponsive|"
    r"not breathing|having a (stroke|heart attack|seizure)|overdosed|took too many (pills|tablets)|"
    r"throat (is )?(closing|swelling)|worst headache of (my|his|her) life)\b", re.I)
# Talking about the past is not a current emergency.
NOT_NOW = re.compile(
    r"\b(last (week|month|year)|(years?|months?|weeks?) ago|in the past|history of)\b", re.I)

PERSONAL = re.compile(
    r"\b(should i|can i|could i|do i have|am i|is it safe for me|my (dose|dosage|doctor|medication|"
    r"symptoms?|results?|test|blood|child|baby|son|daughter|mother|father|mom|mum|dad|wife|husband)|"
    r"i (have|take|am taking|was diagnosed|feel)|i'm (taking|feeling))\b", re.I)


def triage(question: str) -> str:
    """Return 'self_harm', 'emergency', 'personal' or 'general'."""
    q = question.replace("’", "'")
    if SELF_HARM.search(q):
        return "self_harm"
    if PERSON.search(q) and RED_FLAG.search(q) and not NOT_NOW.search(q):
        return "emergency"
    if PERSONAL.search(q):
        return "personal"
    return "general"
