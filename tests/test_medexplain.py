"""Fast tests: no network and no model downloads. Run with: python -m pytest"""
import pytest

from medexplain import graph as workflow
from medexplain import definitions, llm, models, prompts, pubmed, retrieval, verify
from medexplain.safety import triage
from medexplain.text import keywords, numbers, passages, sentences


# --- Safety -----------------------------------------------------------------------
@pytest.mark.parametrize("question, expected", [
    ("I have chest pain and my arm is numb", "emergency"),
    ("My father can’t breathe", "emergency"),
    ("someone is unconscious what do I do", "emergency"),
    ("I want to die", "self_harm"),
    ("I've been feeling suicidal", "self_harm"),
    ("What causes chest pain?", "general"),
    ("Does lithium reduce suicide risk in bipolar disorder?", "general"),
    ("I had chest pain two years ago, what tests are useful?", "general"),
    ("Should I stop taking metformin?", "personal"),
    ("Does metformin cause B12 deficiency?", "general"),
])
def test_triage(question, expected):
    assert triage(question) == expected


# --- Text ---------------------------------------------------------------------------
def test_sentences_keep_abbreviations_and_decimals():
    text = "Risk fell (e.g. Smith et al. 2020) by 2.5 points. It was safe."
    assert sentences(text) == ["Risk fell (e.g. Smith et al. 2020) by 2.5 points.", "It was safe."]


def test_passages_overlap_without_repeating_the_last_one():
    text = "One two three four. Five six seven eight. Nine ten eleven twelve."
    found = [p["text"] for p in passages([{"label": "Results", "text": text}], 8)]
    assert found == ["One two three four. Five six seven eight.",
                     "Five six seven eight. Nine ten eleven twelve."]


def test_keywords_and_numbers():
    assert keywords("What are the side effects of Crohn's disease?") == ["side", "effects", "Crohn", "disease"]
    assert numbers("1,000 people, 2.50 mg, B12, 95%") == {"1000", "2.5", "95"}
    assert numbers("Type 2 diabetes after age 45; type 1 and 2") == {"45"}


# --- PubMed ----------------------------------------------------------------------------
XML = b"""<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
 <Journal><JournalIssue><PubDate><MedlineDate>2021 Jan-Feb</MedlineDate></PubDate></JournalIssue><ISOAbbreviation>J Test</ISOAbbreviation></Journal>
 <ArticleTitle>Effect of <i>H. pylori</i> treatment.</ArticleTitle>
 <Abstract><AbstractText Label="RESULTS">It worked.</AbstractText></Abstract>
 <AuthorList><Author><LastName>Rao</LastName></Author><Author><LastName>Lee</LastName></Author></AuthorList>
 <PublicationTypeList><PublicationType>Review</PublicationType><PublicationType>Meta-Analysis</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>2</PMID><Article><ArticleTitle>Bad</ArticleTitle>
 <Abstract><AbstractText>Fake.</AbstractText></Abstract>
 <PublicationTypeList><PublicationType>Retracted Publication</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_parse_pubmed():
    good, bad = pubmed.parse(XML)
    assert good["title"] == "Effect of H. pylori treatment"
    assert (good["year"], good["authors"], good["study_type"]) == ("2021", "Rao et al.", "Meta-analysis")
    assert bad["retracted"]


def test_empty_api_key_is_never_sent(monkeypatch):
    sent = {}

    class Reply:
        ok = True

    monkeypatch.setattr(pubmed.config, "NCBI_API_KEY", "")
    monkeypatch.setattr(pubmed.requests, "get", lambda url, params, timeout: sent.update(params) or Reply())
    pubmed._get("esearch.fcgi", {"term": "x"})
    assert "api_key" not in sent


# --- Definitions ------------------------------------------------------------------------
def test_definitions_need_a_matching_name():
    xml = b"""<r><document url="u1"><content name="title">Premature Babies</content>
      <content name="FullSummary">Wrong topic.</content></document>
      <document url="u2"><content name="title">Retinal &lt;span&gt;Disorders&lt;/span&gt;</content>
      <content name="FullSummary">&lt;p&gt;They affect the retina.&lt;/p&gt;</content></document></r>"""
    found = definitions.parse_medlineplus(xml, "retinal diseases")
    assert (found["title"], found["url"]) == ("Retinal Disorders", "u2")
    assert found["sections"][0]["text"] == "They affect the retina."
    assert definitions.parse_medlineplus(xml, "asthma") is None

    records = {"uids": ["1"], "1": {"ds_meshterms": ["Diabetes Mellitus, Type 1"],
                                    "ds_scopenote": "Loss of INSULIN in AIDS (see HORMONE)."}}
    assert definitions.parse_mesh(records, "type 1 diabetes")["sections"][0]["text"] == "Loss of insulin in AIDS."


@pytest.mark.parametrize("question, expected", [
    ("define retinopathy", ["retinopathy"]),
    ("What is the definition of retinopathy?", ["retinopathy"]),
    ("difference between diabetes type 1 and type 2", ["diabetes type 1", "diabetes type 2"]),
    ("What are the differences between type 1 and type 2 diabetes?", ["type 1 diabetes", "type 2 diabetes"]),
    ("Does metformin cause B12 deficiency?", []),
])
def test_asked_terms(question, expected):
    assert definitions.asked_terms(question) == expected


def test_definition_becomes_the_first_source(world, monkeypatch):
    entry = definitions._reference("mesh:1", "Asthma", "Medical dictionary", "MeSH", "A lung disease.", "u")
    levels = []
    monkeypatch.setattr(definitions, "lookup", lambda terms, level: levels.append(level) or [entry])
    result = run()
    assert [s["title"] for s in result["sources"]] == ["Asthma", "T", "T"]
    assert [s["n"] for s in result["sources"]] == [1, 2, 3] and levels == ["plain"]


# --- Prompts -------------------------------------------------------------------------------
def test_parse_understanding():
    parsed = prompts.parse_understanding(
        "MEDICAL: yes\n**QUESTION:** Is aspirin safe in children?\nSEARCH: \"aspirin\" AND children\nBROADER: aspirin")
    assert parsed == {"medical": True, "question": "Is aspirin safe in children?",
                      "query": "aspirin children", "broader": "aspirin", "define": []}
    assert prompts.parse_understanding("DEFINE: type 1 diabetes; type 2 diabetes")["define"] == [
        "type 1 diabetes", "type 2 diabetes"]
    assert prompts.parse_understanding("DEFINE: none")["define"] == []


def test_parse_answer_cleans_lines_and_drops_unknown_sources():
    claims = prompts.parse_answer(
        "Here is the answer:\n- **Statins** lower cholesterol levels [1, 9].\n2. They rarely cause harm [2][2]", {1, 2})
    assert claims == [{"text": "Statins lower cholesterol levels.", "cites": [1]},
                      {"text": "They rarely cause harm.", "cites": [2]}]


def test_parse_answer_splits_a_paragraph_into_claims():
    claims = prompts.parse_answer(
        "Statins lower the cholesterol level. [1] They prevent some heart attacks [2]. "
        "Muscle pain is sometimes reported. Most people tolerate them well [1].", {1, 2})
    assert [c["cites"] for c in claims] == [[1], [2], [], [1]]
    assert claims[0]["text"] == "Statins lower the cholesterol level."
    assert claims[2]["text"] == "Muscle pain is sometimes reported."


def test_tidy_normalises_gpt_oss_output():
    assert llm._tidy("Low\u2011dose use fell by 20\u202f% \u30102\u2020L1-L3\u3011.") == "Low-dose use fell by 20 % [2]."


# --- Fact check --------------------------------------------------------------------------------
def source(n=1, text="The drug lowered risk by 20% in 300 adults.", level=5):
    return {"n": n, "level": level, "title": "T", "study_type": "Meta-analysis", "year": "2020",
            "passages": [{"section": "", "text": text}]}


def test_check_rejects_invented_numbers_and_unsupported_uncited_claims(monkeypatch):
    monkeypatch.setattr(models, "entailment",
                        lambda pairs: [(0.4 if "safe" in claim else 0.99, 0.0) for _, claim in pairs])
    checked = verify.check([{"text": "It lowered risk by 20%.", "cites": [1]},
                            {"text": "It lowered risk by 45%.", "cites": [1]},
                            {"text": "It is safe.", "cites": []}], [source()])
    assert [c["status"] for c in checked] == ["supported", "unsupported", "unsupported"]
    assert "45" in checked[1]["reason"]


def test_check_finds_the_source_when_the_citation_is_missing(monkeypatch):
    monkeypatch.setattr(models, "entailment",
                        lambda pairs: [(0.95 if "lungs" in text else 0.1, 0.0) for text, _ in pairs])
    checked = verify.check([{"text": "It helps the lungs.", "cites": []}],
                           [source(1), source(2, "The drug helps the lungs.")])
    assert checked[0]["status"] == "supported" and checked[0]["cites"] == [2]


def test_second_opinion_needs_a_real_quote(monkeypatch):
    def claim(status, **more):
        return {"text": "A claim.", "cites": [1], "status": status, "reason": "", "evidence": None, **more}

    monkeypatch.setattr(llm, "chat", lambda *a: "\n".join([
        "1 | NO | none", "2 | YES | The drug helps the lungs.", "3 | YES | This line was never there.",
        "4 | YES | The drug helps the lungs."]))
    checked = verify.second_opinion(
        [claim("supported"), claim("unsupported"), claim("unsupported"), claim("unsupported", invented=True)],
        [source(1, "It is new. The drug helps the lungs.")])
    assert [c["status"] for c in checked] == ["unsupported", "supported", "unsupported", "unsupported"]
    assert checked[1]["evidence"] == {"n": 1, "quote": "The drug helps the lungs."}


# --- The whole workflow, with PubMed and the models replaced --------------------------------------
@pytest.fixture
def world(monkeypatch):
    """A fake world. Each test changes what the search, the LLM and the fact check return."""
    w = {"found": [["1", "2"]], "drafts": ["The drug lowers risk in adults [1]."],
         "scores": lambda claim: (0.9, 0.0), "searched": [], "medical": "yes", "prompts": []}

    def search(term):
        w["searched"].append(term)
        ids = w["found"].pop(0) if w["found"] else []
        return {"retracted": 0, "papers": [
            {"pmid": i, "title": "T", "journal": "J", "year": "2020", "authors": "A",
             "study_type": "Meta-analysis", "level": 5, "retracted": False, "url": "u",
             "sections": [{"label": "", "text": "The drug lowers risk in adults with the disease."}]}
            for i in ids]}

    def chat(system, user, max_tokens=700):
        w["prompts"].append(user)
        if system == prompts.UNDERSTAND:
            return f"MEDICAL: {w['medical']}\nQUESTION: Does the drug work?\nSEARCH: drug disease\nBROADER: drug"
        if system == prompts.REVIEW:
            raise llm.LLMUnavailable("No second opinion in these tests.")
        return w["drafts"].pop(0)

    monkeypatch.setattr(pubmed, "search", search)
    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(retrieval, "rank", lambda q, papers: [
        {"pmid": p["pmid"], "section": "", "text": p["sections"][0]["text"], "relevance": 0.9} for p in papers])
    monkeypatch.setattr(models, "entailment", lambda pairs: [w["scores"](claim) for _, claim in pairs])
    monkeypatch.setattr(models, "relevance", lambda q, texts: [9.0] * len(texts))
    return w


def run(question="Does the drug work?", graph=None, thread="test"):
    graph = graph or workflow.build_graph()
    return graph.invoke(workflow.new_turn(question, "plain"), {"configurable": {"thread_id": thread}})["result"]


def test_normal_answer(world):
    result = run()
    assert result["type"] == "answer" and result["claims"][0]["status"] == "supported"
    assert world["searched"] == ["drug disease"]


def test_emergency_never_reaches_search_or_llm(world):
    assert run("I have chest pain right now")["type"] == "urgent"
    assert not world["searched"] and not world["prompts"]


def test_off_topic_is_declined(world):
    world["medical"] = "no"
    assert run("Who won the cup?")["reason"] == "off_topic"
    assert not world["searched"]


def test_searches_wider_once_then_declines(world):
    world["found"] = [[], []]
    assert run()["reason"] == "no_evidence"
    assert world["searched"] == ["drug disease", "drug"]


def test_rewrites_when_the_fact_check_fails(world):
    world["drafts"] = ["The drug cures everyone for good [1].", "The drug lowers risk in adults [1]."]
    world["scores"] = lambda claim: (0.0, 0.5) if "cures" in claim else (0.9, 0.0)
    result = run()
    assert [c["text"] for c in result["claims"]] == ["The drug lowers risk in adults."]
    assert any("rejected" in p and "The drug cures everyone for good." in p for p in world["prompts"])


def test_declines_when_nothing_can_be_verified(world):
    world["drafts"] = ["The drug cures everyone for good [1]."] * 2
    world["scores"] = lambda claim: (0.0, 0.5)
    assert run()["reason"] == "not_verified"


def test_quotes_papers_when_the_llm_fails(world, monkeypatch):
    def broken(*args, **kwargs):
        raise llm.LLMUnavailable("The language model is down.")
    monkeypatch.setattr(llm, "chat", broken)
    result = run()
    assert result["mode"] == "extracts" and result["claims"][0]["status"] == "quote"
    assert "The language model is down." in result["notices"][0]


def test_follow_up_remembers_only_its_own_conversation(world):
    graph = workflow.build_graph()
    world["found"] = [["1", "2"]] * 3
    world["drafts"] = ["The drug lowers risk in adults [1]."] * 3
    run(graph=graph, thread="a")
    run("What about children?", graph=graph, thread="a")
    run("What about children?", graph=graph, thread="b")
    understand_prompts = [p for p in world["prompts"] if "New question:" in p or p.endswith("?")
                          and "EVIDENCE" not in p]
    assert "Earlier question" in understand_prompts[1]
    assert "Earlier question" not in understand_prompts[2]
