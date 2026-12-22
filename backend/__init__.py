"""Ujir backend: the single object the UI talks to.

Every method is blocking and safe to call from a worker thread.

Where things live:
    config.py      paths, model folders, chunk sizes, generation settings
    apis.py        EVERY external web API (arXiv, Semantic Scholar, OpenAlex,
                   Hugging Face, Unpaywall) and PDF downloads; the only file that uses the network
    models.py      loads the embedder and reranker (never runs them)
    embeddings.py  text -> vectors
    rerank.py      relevance scores for (question, passage) pairs
    llm.py         text generation via the local Ollama server (localhost only)
    prompts.py     the prompts sent to the LLM
    translate.py   Bangla question -> English, English answer -> Bangla
    pdf.py         PDF -> clean page texts + sections
    chunking.py    pages -> token-window chunks
    ingest.py      the add-a-PDF pipeline (pdf -> chunking -> embeddings -> store)
    store.py       Qdrant vector store
    manifest.py    JSON lists of books / papers
    papers.py      paper search: parse API results, merge duplicates, rank, download
    rag.py         question answering: retrieve, rerank, generate, citations
"""
from pathlib import Path

from . import config, embeddings, llm, models, papers as _papers, rag, store
from .ingest import ingest as _ingest
from .manifest import Manifest


class Backend:
    def __init__(self):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.books = Manifest("books.json")
        self.papers = Manifest("papers.json")
        self.notes = []          # one-off warnings for the UI to show (e.g. reranker fallback)

    # ---------------- settings ----------------
    def configure(self, embed_model=None, llm_model=None, embed_device=None,
                  rerank_model=None, use_reranker=None, **_):
        models.configure(embed_model=embed_model, device=embed_device,
                         rerank_model=rerank_model, use_reranker=use_reranker)
        llm.set_model(llm_model)

    @staticmethod
    def defaults():
        return {"embed_model": config.EMBED_MODEL, "llm_model": config.OLLAMA_MODEL,
                "rerank_model": config.RERANK_MODEL}

    @staticmethod
    def llm_models():
        return llm.list_models()

    def warm_up(self):
        """Load the embedding model ahead of its first use (search ranking, questions,
        adding PDFs), then ask Ollama to load the LLM. The reranker loads on the first question."""
        if config.MODELS_ON_HOLD:
            return
        # the slow part (~13 s); imported here so the model lock below is held only ~2 s
        import sentence_transformers  # noqa: F401
        embeddings.embed_query("warm up")          # loads the model and its GPU kernels
        try:
            llm.preload()
        except RuntimeError:
            pass        # Ollama not running or model missing: the first question explains it

    def close(self):
        store.close()

    # ---------------- books ----------------
    def list_books(self):
        return sorted(({"book_id": k, **v} for k, v in self.books.items()),
                      key=lambda b: b["title"].lower())

    def ingest(self, path, progress=lambda msg, pct: None):
        return _ingest(path, config.BOOKS_COLLECTION, self.books, kind="book", progress=progress)

    def remove_book(self, book_id):
        store.delete_doc(config.BOOKS_COLLECTION, book_id)
        self.books.pop(book_id)

    # ---------------- papers ----------------
    def list_papers(self):
        return sorted(({"paper_id": k, **v} for k, v in self.papers.items()),
                      key=lambda p: p["title"].lower())

    def saved_keys(self):
        return {k for _, v in self.papers.items() for k in v.get("keys", [])}

    def search_papers(self, query, sources=None, limit=10, on_partial=None, author=""):
        """(ranked papers, {source: error message}); on_partial gets the same pair as sources answer."""
        return _papers.search(query, sources, limit, on_partial, author)

    def trending_papers(self, limit=30):
        """(papers, {}) — same shape as search_papers."""
        return _papers.trending(limit), {}

    def paper_pdf(self, paper):
        """The paper's PDF as bytes, for reading it inside the app: the saved copy if
        the paper is in the library, otherwise downloaded."""
        keys = set(paper.get("all_keys") or [])
        for _, entry in self.papers.items():
            path = Path(entry.get("path") or "")
            if keys & set(entry.get("keys", [])) and path.is_file():
                return path.read_bytes()
        return _papers.pdf_bytes(paper)

    def save_paper(self, paper, progress=lambda msg, pct: None):
        progress("Downloading PDF", 1)
        path = _papers.download_pdf(paper, config.PAPERS_DIR)
        if config.MODELS_ON_HOLD:                    # PDF is on disk; indexing needs the embedder
            progress(f"Downloaded to {path}", 100)
            return "downloaded"
        extra = {"title": paper["title"], "authors": ", ".join(paper["authors"][:8]),
                 "year": paper.get("year"), "doi": paper.get("doi"),
                 "url": paper.get("page_url"), "keys": paper.get("all_keys") or []}
        doc_id, status = _ingest(path, config.PAPERS_COLLECTION, self.papers, kind="paper",
                                 extra=extra, progress=progress)
        entry = self.papers.get(doc_id)
        if entry is not None:                                    # remember every identity key
            entry["keys"] = sorted(set(entry.get("keys", [])) | set(extra["keys"]))
            self.papers.put(doc_id, entry)
        return status

    def remove_paper(self, paper_id):
        store.delete_doc(config.PAPERS_COLLECTION, paper_id)
        entry = self.papers.pop(paper_id)
        if entry and entry.get("path"):
            Path(entry["path"]).unlink(missing_ok=True)

    # ---------------- questions ----------------
    def retrieve(self, question, scope="books", doc_id=None, top_k=6):
        return rag.retrieve(question, scope, doc_id, top_k, notes=self.notes)

    def ask(self, question, scope="books", doc_id=None, top_k=6, on_partial=None):
        """on_partial gets the answer so far while the model is writing it."""
        return rag.ask(question, scope, doc_id, top_k, notes=self.notes, on_text=on_partial)
