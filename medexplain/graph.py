"""The LangGraph workflow. Read build_graph() at the bottom first: it is the whole project.

Each node takes the shared state and returns only the fields that it changed."""
import operator
import re
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from . import config, definitions, llm, models, prompts, pubmed, retrieval, safety, verify
from .text import keywords, passages, sentences


class State(TypedDict, total=False):
    question: str                # what the user typed
    level: str                   # plain | clinical
    risk: str                    # result of the safety check
    standalone: str              # the question, readable without the conversation
    medical: bool
    query: str                   # PubMed search terms
    broader: str                 # wider terms, used if the first search finds too little
    define: list[str]            # terms to look up, for "what is ..." questions
    definitions: list[dict]
    searches: int
    papers: list[dict]
    sources: list[dict]          # numbered papers with their relevant passages
    mode: str                    # written (by a language model) | extracts (quoted)
    draft: list[dict]            # claims that still need the fact check
    drafts: int
    claims: list[dict]           # claims that passed
    withheld: list[dict]         # claims that failed
    notices: list[str]
    result: dict                 # what the web page shows
    history: Annotated[list[dict], operator.add]   # kept between questions


def new_turn(question: str, level: str) -> State:
    """Fresh values for every field except history, which the checkpointer remembers."""
    return {"question": question, "level": level, "risk": "general", "standalone": question,
            "medical": True, "query": "", "broader": "", "define": [],
            "definitions": [], "searches": 0, "papers": [],
            "sources": [], "mode": "written", "draft": [], "drafts": 0, "claims": [],
            "withheld": [], "notices": [], "result": {}, "history": []}


def _progress(stage: str, detail: str = "", done: bool = True) -> None:
    """Tell the web page what is happening right now."""
    get_stream_writer()({"stage": stage, "detail": detail, "done": done})


# --- Nodes ----------------------------------------------------------------------------

def triage(state: State) -> State:
    risk = safety.triage(state["question"])
    _progress("triage", {"general": "No urgent warning signs",
                         "personal": "Personal question, so a caution is added"
                         }.get(risk, "Possible emergency, stopping here"))
    notices = []
    if risk == "personal":
        notices = ["This is general research, not advice about your own situation. Please talk to "
                   "a doctor or pharmacist before changing anything."]
    return {"risk": risk, "notices": notices}


def urgent(state: State) -> State:
    """Skip all AI. A person in danger needs help, not a literature review."""
    return {"result": {"type": "urgent", "kind": state["risk"]}}


def understand(state: State) -> State:
    _progress("understand", done=False)
    question, history = state["question"], state.get("history", [])[-2:]
    try:
        reply = llm.chat(prompts.UNDERSTAND, prompts.understand_input(question, history), 200)
        parsed = prompts.parse_understanding(reply)
    except llm.LLMUnavailable:
        parsed = {}                      # a keyword search still works; generate() tells the user

    standalone = parsed.get("question") or question
    if history and re.match(r"(what|how) about\b|and\b", standalone, re.I):
        # Not rewritten: there is no language model, or a small one copied the question.
        standalone = f"{history[-1]['question']} {question}"
    terms = keywords(standalone)
    query = parsed.get("query") or " ".join(terms[:6])
    broader = parsed.get("broader") or " ".join(sorted(terms, key=len, reverse=True)[:2])
    medical = parsed.get("medical", True) and bool(query)
    define = parsed.get("define") or definitions.asked_terms(standalone)
    _progress("understand", f"Key terms: {query}" if medical else "Not a medical question")
    return {"standalone": standalone, "query": query, "broader": broader, "medical": medical,
            "define": define}


def search(state: State) -> State:
    again = state["searches"] > 0
    terms = state["broader"] if again else state["query"]
    _progress("search", f"Too little found, trying: {terms}" if again else "", done=False)
    found = pubmed.search(terms)
    papers = {p["pmid"]: p for p in state["papers"] + found["papers"]}   # keep earlier finds
    meanings = state["definitions"] if again else definitions.lookup(state["define"], state["level"])
    detail = f"{len(papers)} papers found"
    if meanings:
        detail += f", {len(meanings)} {'definition' if len(meanings) == 1 else 'definitions'}"
    if found["retracted"]:
        detail += f", {found['retracted']} retracted removed"
    _progress("search", detail)
    return {"papers": list(papers.values()), "definitions": meanings, "searches": state["searches"] + 1}


def rank(state: State) -> State:
    _progress("rank", done=False)
    papers = {p["pmid"]: p for p in state["papers"]}
    sources: dict[str, dict] = {}
    for entry in state["definitions"]:   # already matched by name, so they skip the ranking
        about = {k: v for k, v in entry.items() if k not in ("sections", "retracted")}
        sources[entry["pmid"]] = {"n": len(sources) + 1, **about,
                                  "passages": passages(entry["sections"], config.CHUNK_WORDS)[:3]}
    for passage in retrieval.rank(state["standalone"], state["papers"]):
        pmid = passage.pop("pmid")
        if pmid not in sources:
            paper = {k: v for k, v in papers[pmid].items() if k not in ("sections", "retracted")}
            sources[pmid] = {"n": len(sources) + 1, **paper, "passages": []}
        sources[pmid]["passages"].append(passage)
    _progress("rank", f"{len(sources)} relevant enough to use")
    return {"sources": list(sources.values())}


def generate(state: State) -> State:
    _progress("generate", "Rewriting after the fact check" if state["drafts"] else "", done=False)
    sources, notices = state["sources"], state["notices"]
    try:
        reply = llm.chat(
            prompts.ANSWER.format(style=prompts.STYLE[state["level"]]),
            prompts.answer_input(state["standalone"], sources,
                                 [c["text"] for c in state["withheld"]]))
        draft, mode = prompts.parse_answer(reply, {s["n"] for s in sources}), "written"
        detail = f"{len(draft)} statements drafted"
    except llm.LLMUnavailable as error:
        draft = _definition(sources) or _extracts(state["query"], sources)
        mode = "extracts"
        detail = f"{len(draft)} key sentences quoted"
        notices = notices + [f"{error} Showing sentences quoted directly from the papers instead."]
    _progress("generate", detail)
    return {"draft": draft, "mode": mode, "drafts": state["drafts"] + 1, "notices": notices}


# Sentences that only announce a topic or describe the method, instead of stating a finding.
_NOT_A_FINDING = re.compile(
    r"\b(we|our|i)\b|\b(this|present|current) (review|article|paper|study|chapter|meta-analysis)\b|"
    r"\b(aims?|aimed|objective|purpose)\b|\b(were|was) (searched|included|excluded|performed|conducted)\b|"
    r"\b(is|are) (discussed|reviewed|presented)\b|"
    r"^(This|These|Those|It|They|However|Moreover|Furthermore|Therefore|Thus|Here|Finally|"
    r"In contrast|In addition|Additionally|\d)\b", re.I)
_SKIP_SECTION = re.compile(r"aim|objective|purpose|method|design|background|introduction|search|data", re.I)


def _definition(sources: list[dict]) -> list[dict]:
    """Without a language model: how the definitions open. The first kind suits the reader best."""
    entries = [s for s in sources if s["study_type"] in definitions.KINDS]
    quotes = []
    for source in entries:
        if source["study_type"] == entries[0]["study_type"]:
            statements = [s for s in sentences(source["passages"][0]["text"]) if not s.endswith("?")]
            quotes += [{"text": s, "cites": [source["n"]]} for s in statements[:3]]
    return quotes


def _extracts(query: str, sources: list[dict]) -> list[dict]:
    """Without a language model: the most relevant sentence of each paper, word for word."""
    options = []
    for source in sources:
        for passage in source["passages"]:
            if _SKIP_SECTION.search(passage["section"]):
                continue
            for sentence in sentences(passage["text"]):
                if (8 <= len(sentence.split()) <= 60 and sentence.endswith(".")
                        and not _NOT_A_FINDING.search(sentence)):
                    options.append((source["n"], sentence))
    scores = models.relevance(query, [s for _, s in options])
    best: dict[int, tuple[float, str]] = {}
    for (n, sentence), score in zip(options, scores):
        if score >= config.MIN_RELEVANCE and (n not in best or score > best[n][0]):
            best[n] = (score, sentence)
    top = sorted(best.items(), key=lambda item: -item[1][0])[:5]
    return [{"text": sentence, "cites": [n]} for n, (_, sentence) in top]


def check(state: State) -> State:
    if state["mode"] == "extracts":
        _progress("check", "Direct quotes, nothing to check" if state["draft"] else "No clear quote found")
        return {"claims": [{**c, "status": "quote", "score": 1.0, "reason": "Quoted word for word.",
                            "evidence": {"n": c["cites"][0], "quote": c["text"]}}
                           for c in state["draft"]], "withheld": []}

    _progress("check", done=False)
    checked = verify.second_opinion(verify.check(state["draft"], state["sources"]), state["sources"])
    passed = [c for c in checked if c["status"] != "unsupported"]
    failed = [c for c in checked if c["status"] == "unsupported"]
    _progress("check", f"{len(passed)} of {len(checked)} statements passed")
    if len(passed) < len(state["claims"]):     # a second draft can be worse; keep the better one
        return {"draft": []}
    return {"claims": passed, "withheld": failed}


def finish(state: State) -> State:
    answer = " ".join(c["text"] for c in state["claims"])
    return {
        "result": {"type": "answer", "mode": state["mode"], "claims": state["claims"],
                   "withheld": state["withheld"], "sources": state["sources"],
                   "strength": verify.evidence_strength(state["claims"], state["sources"]),
                   "notices": state["notices"]},
        "history": [{"question": state["standalone"], "answer": answer}],
    }


def decline(state: State) -> State:
    """Saying "I don't know" is a feature: a weak answer about health can do harm."""
    reason = ("off_topic" if not state["medical"]
              else "no_evidence" if not state["sources"]
              else "no_quote" if state["mode"] == "extracts"
              else "not_verified")
    return {"result": {"type": "declined", "reason": reason, "query": state["query"],
                       "sources": state["sources"], "notices": state["notices"]}}


# --- Decisions --------------------------------------------------------------------------

def after_triage(state: State) -> str:
    return "urgent" if state["risk"] in ("emergency", "self_harm") else "understand"


def after_understand(state: State) -> str:
    return "search" if state["medical"] else "decline"


def after_rank(state: State) -> str:
    can_retry = state["searches"] < config.MAX_SEARCHES and state["broader"] != state["query"]
    if len(state["sources"]) < config.MIN_PAPERS and can_retry:
        return "search"
    return "generate" if state["sources"] else "decline"


def after_check(state: State) -> str:
    too_few = state["withheld"] and len(state["claims"]) < config.MIN_CLAIMS
    if state["mode"] == "written" and too_few and state["drafts"] < config.MAX_DRAFTS:
        return "generate"
    return "finish" if state["claims"] else "decline"


def build_graph():
    g = StateGraph(State)
    for node in (triage, urgent, understand, search, rank, generate, check, finish, decline):
        g.add_node(node.__name__, node)

    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", after_triage, ["urgent", "understand"])
    g.add_conditional_edges("understand", after_understand, ["search", "decline"])
    g.add_edge("search", "rank")
    g.add_conditional_edges("rank", after_rank, ["search", "generate", "decline"])
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", after_check, ["generate", "finish", "decline"])
    for last in ("urgent", "finish", "decline"):
        g.add_edge(last, END)

    return g.compile(checkpointer=InMemorySaver())
