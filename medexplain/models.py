"""The Hugging Face models that run on this computer. Each one loads once, on first use.

torch and transformers take many seconds to import, so they are imported inside the functions.
The web page can then open straight away while warm_up() runs in the background."""
from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from . import config

_lock = threading.RLock()   # the models are shared by all requests, so requests take turns


def load(loader, name: str, **options):
    """Use the copy on disk if there is one; only go online when something is missing."""
    try:
        return loader(name, local_files_only=True, **options)
    except (OSError, ValueError):
        return loader(name, **options)


class _PairScorer:
    """A cross-encoder: reads two texts together and returns raw scores for the pair."""

    def __init__(self, name: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = load(AutoTokenizer.from_pretrained, name)
        self.model = load(AutoModelForSequenceClassification.from_pretrained, name).float().eval()

    def __call__(self, pairs: list[tuple[str, str]], batch: int = 16):
        import torch
        # Pairs of similar length share a batch, so little time is spent on padding.
        order = sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
        out = []
        with torch.inference_mode():
            for i in range(0, len(pairs), batch):
                first, second = zip(*(pairs[j] for j in order[i:i + batch]))
                inputs = self.tokenizer(list(first), list(second), truncation=True,
                                        padding=True, max_length=384, return_tensors="pt")
                out.append(self.model(**inputs).logits)
        return torch.cat(out)[torch.tensor(order).argsort()]   # back to the original order


@lru_cache
def _embedder():
    from sentence_transformers import SentenceTransformer
    return load(SentenceTransformer, config.EMBED_MODEL, device="cpu")


@lru_cache
def _reranker():
    return _PairScorer(config.RERANK_MODEL)


@lru_cache
def _nli():
    scorer = _PairScorer(config.NLI_MODEL)
    labels = {name.lower(): i for i, name in scorer.model.config.id2label.items()}
    return scorer, labels["entailment"], labels["contradiction"]


def embed(texts: list[str]) -> np.ndarray:
    with _lock:
        return _embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def relevance(question: str, texts: list[str]) -> list[float]:
    """How well each text answers the question. Above 0 means more likely relevant than not."""
    if not texts:
        return []
    with _lock:
        return _reranker()([(question, t) for t in texts]).squeeze(-1).tolist()


def entailment(pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
    """For each (evidence, claim): the probability that it supports, and contradicts, the claim."""
    if not pairs:
        return []
    with _lock:
        scorer, yes, no = _nli()
        probabilities = scorer(pairs).softmax(-1)
    return [(float(p[yes]), float(p[no])) for p in probabilities]


def warm_up() -> None:
    embed(["ready"])
    relevance("ready", ["ready"])
    entailment([("ready", "ready")])
