"""Add one PDF to the library: read -> chunk -> embed -> store.

The steps themselves live in:
    pdf.py         read pages and sections
    chunking.py    cut into token windows
    embeddings.py  turn chunks into vectors
    store.py       save vectors in Qdrant
    manifest.py    record the document for fast listing
"""
import hashlib
import time
from pathlib import Path

from . import chunking, embeddings, pdf, store


def file_hash(path):
    """SHA-256 of the file: the document's id, so the same PDF is never added twice."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest(path, collection, manifest, kind="book", extra=None, progress=lambda m, p: None):
    """Add one PDF. Returns (doc_id, status) where status is 'added' or 'duplicate'."""
    path = Path(path)
    name = path.stem
    progress(f"Checking {name}", 2)
    doc_id = file_hash(path)
    if manifest.get(doc_id):
        progress(f"Already in library: {name}", 100)
        return doc_id, "duplicate"

    progress(f"Reading pages of {name}", 5)
    meta, pages, sections = pdf.read_pdf(path)
    if not any(t for _, t in pages):
        raise RuntimeError(f"'{path.name}' has no selectable text. It is probably a scanned "
                           "PDF, and OCR isn't supported yet.")

    extra = {k: v for k, v in (extra or {}).items() if v not in (None, "", [])}
    title = extra.pop("title", None) or name
    author = extra.pop("authors", None) or (meta.get("author") or "").strip()

    progress(f"Splitting {name} into chunks", 15)
    chunks = chunking.make_chunks(pages, sections)

    progress(f"Loading embedding model", 18)
    dim = embeddings.embed_dim()
    store.ensure_collection(collection, dim)

    vectors, B = [], 32
    for s in range(0, len(chunks), B):
        vectors.extend(embeddings.embed_docs([c["text"] for c in chunks[s:s + B]], batch_size=B))
        done = min(s + B, len(chunks))
        progress(f"Embedding {name}  ({done}/{len(chunks)} chunks)", 20 + int(72 * done / len(chunks)))

    progress(f"Saving {name}", 94)
    payloads = [{
        "doc_id": doc_id, "kind": kind, "title": title, "author": author,
        "filename": path.name, "chunk": i, **c, **extra,
    } for i, c in enumerate(chunks)]
    store.upsert(collection, [store.point_id(doc_id, i) for i in range(len(chunks))],
                 vectors, payloads)

    manifest.put(doc_id, {
        "title": title, "author": author, "filename": path.name, "path": str(path),
        "pages": len(pages), "chunks": len(chunks),
        "sections": len({c["section"] for c in chunks if c["section"]}),
        "added": time.strftime("%Y-%m-%d %H:%M"), **extra,
    })
    progress(f"Added {name}", 100)
    return doc_id, "added"
