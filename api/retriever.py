import json
import os
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

DATA = Path(os.getenv("DATA_DIR", "data"))


# Build the BM25 index once and reuse it. BM25 is keyword search only, so it
# needs no embedding model and stays light enough for a small container.
@lru_cache(maxsize=1)
def _index():
    chunks = json.loads((DATA / "chunks.json").read_text())
    corpus = [c["text"].lower().split() for c in chunks]
    return chunks, BM25Okapi(corpus)


def search(query, top_k=5):
    chunks, bm25 = _index()
    scores = bm25.get_scores(query.lower().split())
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order[:top_k] if scores[i] > 0]


def format_context(hits):
    return "\n\n".join(f"- {h['title']}: {h['text']}" for h in hits)
