import json
import os
from functools import lru_cache
from pathlib import Path

from src.ranking import KeywordIndex

DATA = Path(os.getenv("DATA_DIR", "data"))


# Build the index once and reuse it. Keyword search needs no embedding model,
# so it stays light enough for a small container.
@lru_cache(maxsize=1)
def _index():
    return KeywordIndex(json.loads((DATA / "chunks.json").read_text()))


def search(query, top_k=5):
    return _index().search(query, top_k)


def format_context(hits):
    return "\n\n".join(f"- {h['title']}: {h['text']}" for h in hits)
