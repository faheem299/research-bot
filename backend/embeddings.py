"""Text -> vectors with the local embedding model (loaded by models.py)."""
from . import config, models


def embed_docs(texts, batch_size=32):
    """Embed passages to store or compare. Vectors are normalized (dot = cosine)."""
    return models.load_embedder().encode(list(texts), batch_size=batch_size,
                                         normalize_embeddings=True, show_progress_bar=False)


def embed_query(text):
    """Embed a search query. BGE models expect a prefix on queries only."""
    return models.load_embedder().encode(config.QUERY_PREFIX + text, normalize_embeddings=True)


def embed_dim():
    """Vector size of the current embedding model."""
    m = models.load_embedder()
    get = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return int(get())
