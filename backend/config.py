"""Paths and defaults. Model locations are the same local folders newDawn uses.

Nothing is ever downloaded: Hugging Face is forced into offline mode, so a wrong
path gives a clear error instead of a surprise multi-GB download.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pathlib import Path

# ---------- local models (from newDawn/src/*.py) ----------
MODELS_DIR = Path(r"E:\NLP\AI_models\hugginface_model\models")
EMBED_MODEL = str(MODELS_DIR / "bge-small-en-v1.5")        # newDawn ingest.py / retrieve.py
RERANK_MODEL = str(MODELS_DIR / "bge-reranker-v2-m3")      # newDawn retrieve.py

# ---------- answers: the local Ollama server (never downloads; you pull models yourself) ----------
OLLAMA_URL = "http://127.0.0.1:11434"      # "localhost" tries IPv6 first: +2 s per call on Windows
OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_KEEP_ALIVE = "30m"      # how long Ollama keeps the model on the GPU after the last answer
NUM_CTX = 8192                 # context window; 10 passages of 400 tokens + the prompt fit with room

# Bangla answers: this Ollama model translates them. Until you pull it, OLLAMA_MODEL does it.
# prompts.answer_to_bangla is written in TranslateGemma's own format; change both together.
TRANSLATE_MODEL = "translategemma:4b"
TRANSLATE_MAX_TOKENS = 3000    # Bangla takes about 3-4x the tokens of the same English text

# True = never load a model: paper search ranks by keyword match, and saving a
# paper only downloads its PDF (it isn't indexed or listed until this is False).
MODELS_ON_HOLD = False

# BGE v1.5 models expect this prefix on queries (not on documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---------- storage ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
QDRANT_DIR = DATA_DIR / "qdrant"
PAPERS_DIR = DATA_DIR / "papers"
BOOKS_COLLECTION = "books"
PAPERS_COLLECTION = "papers"

# ---------- chunking ----------
# The embedder and the reranker read at most 512 tokens; longer chunks are cut off unseen.
# After changing these, books and papers must be removed and added again.
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 60
MIN_CHUNK_TOKENS = 40

# ---------- generation ----------
MAX_NEW_TOKENS = 700
TEMPERATURE = 0.2

# Web API settings (endpoints, timeouts, User-Agent, keys) are in apis.py.
