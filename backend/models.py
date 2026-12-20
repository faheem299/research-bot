"""Lazy, thread-safe loaders for the two models that run inside the app.

This file only loads models; it never runs them. Using them lives in:
    embeddings.py  - embedding model  (load_embedder)
    rerank.py      - reranker model   (load_reranker)
The LLM is not loaded here: it runs in Ollama (see llm.py).

Each model loads on first use and stays in memory. Changing a path in Settings
drops the old model so the new one loads on next use.

Memory on Windows: everything placed on the GPU is also charged against the
system commit limit (RAM + page file), so the models compete with every other
open program. See _readonly_weights for how loading keeps that charge down.
"""
import contextlib
import mmap
import threading
import warnings
from pathlib import Path

from . import config

warnings.filterwarnings("ignore")

_lock = threading.RLock()
_cfg = {
    "embed_model": config.EMBED_MODEL,
    "rerank_model": config.RERANK_MODEL,
    "device": None,                    # None = cuda if available, else cpu
    "use_reranker": True,
}
_embedder = _reranker = None


def _check_dir(path, what):
    p = Path(path)
    if not p.is_dir() or not (p / "config.json").exists():
        raise RuntimeError(
            f"{what} not found at:\n{path}\n\nSet the correct folder in Settings. "
            "Models are only loaded from disk, never downloaded.")
    return str(p)


def _device():
    import torch
    d = _cfg["device"]
    if d == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return d or ("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def _readonly_weights(device):
    """While a model loads onto the GPU, map its weight files read-only.

    safetensors maps each file copy-on-write, and Windows charges the whole file
    against the commit limit while it is open; when that runs out the process
    crashes outright instead of raising an error. A read-only map costs no commit.
    GPU loads only read the files (weights are copied to the GPU), so nothing writes
    to the map. CPU loads keep the default: there the model's weights can be the
    mapped memory itself. Callers hold _lock, so the swap is never seen twice.
    """
    import torch
    original = torch.UntypedStorage.from_file
    if device != "cuda":
        yield
        return

    def from_file(filename, shared=False, nbytes=0):
        if shared:
            return original(filename, shared, nbytes)
        with open(filename, "rb") as fh:                 # the map outlives the file handle
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return torch.frombuffer(mm, dtype=torch.uint8).untyped_storage()

    torch.UntypedStorage.from_file = from_file
    try:
        yield
    finally:
        torch.UntypedStorage.from_file = original


def configure(embed_model=None, rerank_model=None, device=None, use_reranker=None):
    """Update settings; models whose settings changed are reloaded on next use."""
    global _embedder, _reranker
    with _lock:
        if embed_model and embed_model != _cfg["embed_model"]:
            _cfg["embed_model"], _embedder = embed_model, None
        if rerank_model and rerank_model != _cfg["rerank_model"]:
            _cfg["rerank_model"], _reranker = rerank_model, None
        if device and device != _cfg["device"]:
            _cfg["device"], _embedder, _reranker = device, None, None
        if use_reranker is not None:
            _cfg["use_reranker"] = bool(use_reranker)
            if not use_reranker:
                _reranker = None


def load_embedder():
    """The sentence-transformers embedding model."""
    global _embedder
    with _lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer
            path, device = _check_dir(_cfg["embed_model"], "Embedding model"), _device()
            with _readonly_weights(device):
                _embedder = SentenceTransformer(path, device=device, local_files_only=True)
        return _embedder


def load_reranker():
    """The cross-encoder reranker, or None if reranking is turned off."""
    global _reranker
    with _lock:
        if not _cfg["use_reranker"]:
            return None
        if _reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            path, device = _check_dir(_cfg["rerank_model"], "Reranker model"), _device()
            # fp16 on the GPU: half the memory of the fp32 file, same ranking
            kwargs = {"dtype": torch.float16} if device == "cuda" else {}
            with _readonly_weights(device):
                _reranker = CrossEncoder(path, max_length=512, device=device,
                                         local_files_only=True, model_kwargs=kwargs)
        return _reranker
