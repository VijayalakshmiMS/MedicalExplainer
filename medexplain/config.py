"""Every setting lives here. Values come from .env; the defaults run with no keys."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    # An empty value in .env ("NCBI_API_KEY=") means "not set".
    return (os.getenv(name) or "").strip() or default


# --- PubMed -------------------------------------------------------------------
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_API_KEY = _env("NCBI_API_KEY")
NCBI_EMAIL = _env("NCBI_EMAIL")
NCBI_TOOL = _env("NCBI_TOOL", "medexplain")
MEDLINEPLUS = "https://wsearch.nlm.nih.gov/ws/query"   # patient guides; needs no key
REVIEW_RESULTS = 10   # systematic reviews, meta-analyses and guidelines
GENERAL_RESULTS = 15  # any study type

# --- Hugging Face models that run on this computer ------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "ncbi/MedCPT-Cross-Encoder"            # trained on PubMed searches
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"      # "does text A support claim B?"

# --- Retrieval --------------------------------------------------------------------
CHUNK_WORDS = 90
CANDIDATES = 24          # passages handed from hybrid search to the reranker
TOP_PASSAGES = 8         # passages given to the language model
MAX_PER_PAPER = 2        # so that one paper cannot dominate
MIN_RELEVANCE = 3.0      # reranker score below which a passage is ignored (range about -15 to 16)
DESIGN_BONUS = 1.0       # points per study level (1-5), so a meta-analysis wins a near tie
MIN_PAPERS = 2           # fewer relevant papers than this triggers a wider search
MAX_SEARCHES = 2

# --- Fact check ---------------------------------------------------------------------
SUPPORTED = 0.60         # entailment probability needed for "supported"
PARTIAL = 0.25           # between PARTIAL and SUPPORTED the claim is shown with a warning
MAX_DRAFTS = 2
MIN_CLAIMS = 2           # rewrite if fewer statements than this pass; each rewrite costs requests


# --- Language model -------------------------------------------------------------------
@dataclass(frozen=True)
class LLMSettings:
    provider: str        # huggingface | xai | custom | local | none
    model: str = ""
    base_url: str = ""
    api_key: str = ""


def llm_settings() -> LLMSettings:
    provider = _env("LLM_PROVIDER", "auto").lower()
    model = _env("LLM_MODEL")
    if provider == "auto":
        provider = ("huggingface" if _env("HF_TOKEN")
                    else "xai" if _env("XAI_API_KEY")
                    else "none")
    if provider == "huggingface":
        return LLMSettings(provider, model or "meta-llama/Llama-3.3-70B-Instruct",
                           "https://router.huggingface.co/v1", _env("HF_TOKEN"))
    if provider == "xai":
        return LLMSettings(provider, model or _env("XAI_MODEL", "grok-4.20"),
                           "https://api.x.ai/v1", _env("XAI_API_KEY"))
    if provider == "custom":
        return LLMSettings(provider, model, _env("LLM_BASE_URL"), _env("LLM_API_KEY"))
    if provider == "local":
        return LLMSettings(provider, model or "Qwen/Qwen2.5-1.5B-Instruct")
    if provider == "none":
        return LLMSettings("none")
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
