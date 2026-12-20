"""Relevance scoring with the local cross-encoder (loaded by models.py)."""
from . import models


def score(question, texts, batch_size=16):
    """One relevance score per text, or None when reranking is turned off in Settings."""
    model = models.load_reranker()
    if model is None:
        return None
    scores = model.predict([(question, t) for t in texts], batch_size=batch_size,
                           show_progress_bar=False)
    return [float(s) for s in scores]


def disable():
    """Turn reranking off (e.g. after it ran out of memory); results keep vector order."""
    models.configure(use_reranker=False)
