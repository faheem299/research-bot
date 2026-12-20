"""Vector store: embedded, on-disk Qdrant. One collection per kind (books, papers)."""
import threading
import uuid

from qdrant_client import QdrantClient, models as qm

from . import config

_lock = threading.RLock()
_client = None


def client():
    global _client
    with _lock:
        if _client is None:
            config.QDRANT_DIR.mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=str(config.QDRANT_DIR))
        return _client


def close():
    global _client
    with _lock:
        if _client is not None:
            _client.close()
            _client = None


def ensure_collection(name, dim):
    with _lock:
        c = client()
        if not c.collection_exists(name):
            c.create_collection(name, vectors_config=qm.VectorParams(
                size=dim, distance=qm.Distance.COSINE))
            return
        have = c.get_collection(name).config.params.vectors.size
        if have != dim:
            raise RuntimeError(
                f"The '{name}' collection was built with a {have}-dim embedding model, "
                f"but the current one makes {dim}-dim vectors. Switch the embedding model "
                f"back in Settings, or remove everything and re-add it.")


def point_id(doc_id, i):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{i}"))


def upsert(name, ids, vectors, payloads, batch=256):
    with _lock:
        c = client()
        for s in range(0, len(ids), batch):
            c.upsert(name, points=[
                qm.PointStruct(id=i, vector=list(map(float, v)), payload=p)
                for i, v, p in zip(ids[s:s + batch], vectors[s:s + batch], payloads[s:s + batch])
            ], wait=True)


def delete_doc(name, doc_id):
    with _lock:
        c = client()
        if c.collection_exists(name):
            c.delete(name, points_selector=qm.FilterSelector(filter=qm.Filter(must=[
                qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])), wait=True)


def search(name, vector, limit, doc_id=None):
    with _lock:
        c = client()
        if not c.collection_exists(name):
            return []
        flt = None
        if doc_id:
            flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        res = c.query_points(name, query=list(map(float, vector)), limit=limit,
                             query_filter=flt, with_payload=True)
        return [(p.score, p.payload) for p in res.points]
