"""Find the passages that answer the question: hybrid search, then reranking."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config, models
from .text import passages


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ranks(scores) -> np.ndarray:
    """Position of each item when sorted by score; 0 is the best."""
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-np.asarray(scores), kind="stable")] = np.arange(len(scores))
    return ranks


def rank(question: str, papers: list[dict]) -> list[dict]:
    """Return the best passages, each with its paper's pmid and a relevance score."""
    pool = [{"pmid": paper["pmid"], "title": paper["title"], "level": paper["level"], **passage}
            for paper in papers
            for passage in passages(paper["sections"], config.CHUNK_WORDS)]
    if not pool:
        return []
    texts = [f"{p['title']}. {p['text']}" for p in pool]

    # Stage 1, fast: meaning (embeddings) plus exact words (BM25), merged by rank.
    # Reciprocal rank fusion needs no tuning even though the two scores use different scales.
    vectors = models.embed([question] + texts)
    meaning = _ranks(vectors[1:] @ vectors[0])
    exact = _ranks(BM25Okapi([_tokens(t) for t in texts]).get_scores(_tokens(question)))
    fused = 1 / (60 + meaning) + 1 / (60 + exact)
    shortlist = np.argsort(-fused)[:config.CANDIDATES]

    # Stage 2, slower and more accurate: a model that reads question and passage together.
    scores = models.relevance(question, [texts[i] for i in shortlist])
    # Good matches score almost the same, so the strength of the study decides between them.
    ranked = sorted(zip(shortlist, scores),
                    key=lambda item: -(item[1] + config.DESIGN_BONUS * pool[item[0]]["level"]))

    chosen: list[dict] = []
    per_paper: dict[str, int] = {}
    for i, score in ranked:
        passage = pool[i]
        used = per_paper.get(passage["pmid"], 0)
        if score < config.MIN_RELEVANCE or used >= config.MAX_PER_PAPER:
            continue
        per_paper[passage["pmid"]] = used + 1
        chosen.append({"pmid": passage["pmid"], "section": passage["section"],
                       "text": passage["text"], "relevance": round(float(score), 3)})
        if len(chosen) == config.TOP_PASSAGES:
            break
    return chosen
