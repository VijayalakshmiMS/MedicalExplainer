# MedExplain

Ask a health question and get an explanation built from PubMed research. Every sentence is checked
against the paper it cites, and you can see the exact line that supports it. If the evidence is not
good enough, the app says so instead of guessing.

Built with **LangGraph** (the workflow), **Hugging Face** models (search and fact-checking) and
**FastAPI** (the web server). The web page is plain HTML, CSS and JavaScript, with no build step.

> General information only. It cannot diagnose, and it does not replace a doctor or pharmacist.

## Run it

You need Python 3.10 or newer. In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m uvicorn medexplain.api:app --port 8000
```

Open http://localhost:8000. The first start downloads about 1 GB of Hugging Face models.

### Choose a language model

The app runs without any key. It then **quotes** the papers directly. To get written explanations,
set one of these in `.env`. The file is read only at startup, so **restart the server after every change**:

| Option | What to set | Good to know |
|---|---|---|
| Hugging Face | `HF_TOKEN` | Hosted open models. The token needs the "Inference Providers" permission. |
| xAI | `XAI_API_KEY` | Grok, as in v1. |
| Other | `LLM_PROVIDER=custom`, plus `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` | Any OpenAI-compatible service. |
| Groq | `LLM_PROVIDER=custom`, `LLM_MODEL=openai/gpt-oss-120b`, `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_API_KEY` | Each question uses 3 to 5 requests, so a limit of 100 a day is about 20 to 30 questions. `openai/gpt-oss-20b` has its own separate limit. |
| Local | `LLM_PROVIDER=local` | No key and nothing leaves your computer except the PubMed search. Needs 3 GB of disk and about 7 GB of free memory, and takes minutes per answer on a laptop. |

## How a question flows

```mermaid
flowchart TD
    Q([Question]) --> A[1 Safety check]
    A -->|emergency| U([Urgent help])
    A --> B[2 Understand]
    B -->|not medical| N([No reliable answer])
    B --> C[3 Search PubMed]
    C --> D[4 Rank passages]
    D -->|fewer than 2 papers: wider terms| C
    D -->|nothing relevant| N
    D --> E[5 Write]
    E --> F[6 Fact-check]
    F -->|fewer than 2 passed: rewrite once| E
    F -->|nothing passed| N
    F --> G([7 Answer with sources])
```

Follow one question, *"Does metformin cause vitamin B12 deficiency?"*, through the code:

| Step | What happens | File |
|---|---|---|
| 1 Safety check | Fixed rules look for emergencies. None here, so it goes on. | `safety.py` |
| 2 Understand | The language model turns the question into search terms: `metformin vitamin B12 deficiency`. It also uses the conversation to work out follow-ups. | `prompts.py`, `llm.py` |
| 3 Search | Two PubMed searches: reviews and guidelines, then any study. Retracted papers are dropped. About 25 papers come back. For "What is..." questions it also fetches definitions from MedlinePlus (for patients) and MeSH (for professionals). | `pubmed.py`, `definitions.py` |
| 4 Rank | Abstracts are cut into passages of whole sentences. Meaning (embeddings) and exact words (BM25) make a shortlist of 24. MedCPT scores each one against the question. The best 8 stay, at most 2 per paper. | `text.py`, `retrieval.py` |
| 5 Write | The language model writes 4 to 6 single-claim sentences, each with a source number. | `prompts.py` |
| 6 Fact-check | A second model tests whether the cited paper supports each sentence. Figures that are not in the source fail automatically. The language model then re-reads the evidence: it can reject a sentence that goes too far, or rescue a true one by quoting a line that really exists. | `verify.py` |
| 7 Answer | Passed sentences are shown with their evidence and a rating. Failed ones are listed separately with the reason. | `graph.py`, `web/app.js` |

### How LangGraph fits in

Three ideas explain all of `graph.py`:

- **State** is one shared dictionary: the question, the papers, the claims.
- **Nodes** are functions. Each one reads the state and returns what it changed.
- **Edges** decide which node runs next. *Conditional* edges are where the app makes decisions, such
  as "search again" or "decline".

A plain script can only go forwards. The two loops above are the reason to use a graph. LangGraph
also provides the conversation memory (the *checkpointer*) and the live progress on the page.

### The Hugging Face models

| Model | Job |
|---|---|
| `all-MiniLM-L6-v2` | Turns text into vectors, for fast search by meaning |
| `ncbi/MedCPT-Cross-Encoder` | Scores how well a passage matches a question; trained on PubMed searches |
| `cross-encoder/nli-deberta-v3-small` | Decides whether one text supports another; this is the fact-checker |

## What changed from v1

| v1 | Problem | v2 |
|---|---|---|
| Empty `NCBI_API_KEY=` is sent to PubMed | PubMed rejects every search | Empty settings are never sent |
| One shared vector database, wiped for each question | Two users would erase each other's data; old folders pile up on disk | Passages are ranked in memory for each question |
| 3 papers, searched with the raw question | Thin evidence | Two searches, about 25 papers, reviews included |
| Always uses the top 5 chunks | Irrelevant text still reaches the model | A relevance cut-off, then a wider search, then an honest "no" |
| Chunks of 80 words | Sentences are cut in half | Passages of whole sentences |
| "Do not hallucinate" in the prompt | Nothing checks whether it worked | Every sentence is tested against its source |
| Citations listed at the end | You cannot tell which paper backs which claim | Each sentence links to the exact line |
| Stops if the AI service fails | No answer at all | Falls back to quoting the papers |
| Terminal | | Web page with live progress, two reading levels, dark mode |

## Limits worth knowing

- Only abstracts are read, not full papers.
- The fact-checker is a small general-purpose model. It can be wrong in both directions.
- The "Strong / Moderate / Limited" label is a simple count of papers, study types and passed checks.
  It is not a formal clinical grade such as GRADE.
- The relevance cut-off catches weak matches, but it is not a topic filter. Without a language model,
  a non-medical question that happens to match a PubMed paper can get through.
- The safety rules match English phrases and will miss unusual wording.
- Conversations live in memory, so they are lost on restart. The app has no login or usage limits: add
  both before putting it on the internet.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

They cover the safety rules, parsing, the fact-check rules and every route through the graph, with no
network or model downloads.

## Ideas for the next step

1. Build a set of 30 to 50 questions with known answers and measure accuracy, so that changes to the
   prompts and cut-offs can be compared. All cut-offs are in `config.py`.
2. Read full papers from PubMed Central where they are free.
3. Save conversations with LangGraph's SQLite checkpointer.
