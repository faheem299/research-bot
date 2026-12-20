"""Small JSON files ({doc_id: {...}}) that list the library without touching Qdrant."""
import json
import threading

from . import config


class Manifest:
    """{doc_id: {...}} saved as JSON next to the vector store."""

    def __init__(self, filename):
        self.path = config.DATA_DIR / filename
        self._lock = threading.RLock()
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, key):
        with self._lock:
            return self.data.get(key)

    def items(self):
        with self._lock:
            return list(self.data.items())

    def put(self, key, value):
        with self._lock:
            self.data[key] = value
            self._save()

    def pop(self, key):
        with self._lock:
            v = self.data.pop(key, None)
            self._save()
            return v
