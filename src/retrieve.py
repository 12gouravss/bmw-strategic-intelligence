import json
from functools import lru_cache
from pathlib import Path

from src.ranking import KeywordIndex, fuse

DB_DIR = Path("./db")
DATA_DIR = Path("./data")
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATES = 10
SEARCH = "meaning"     # or "both": keywords and meaning, then the reranker. See evaluation/evaluate.py


# The models are big, so they load on first use and are then kept.
@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


# Keyword search needs the raw text, not vectors
def load_chunks():
    with open(DATA_DIR / "chunks.json") as f:
        return json.load(f)


# The keyword index is built once per version of the file, not once per question
@lru_cache(maxsize=1)
def _keyword_index(changed):
    return KeywordIndex(load_chunks())


def keyword_index():
    return _keyword_index((DATA_DIR / "chunks.json").stat().st_mtime_ns)


# Stage 1B: VECTOR semantic search using vector similarity in LanceDB
def vector_search(query, top_k=10):
    import lancedb
    query_vec = embedder().encode(query, normalize_embeddings=True).tolist()
    db = lancedb.connect(str(DB_DIR / "bmw_intel"))
    table = db.open_table("bmw_chunks")
    return table.search(query_vec).limit(top_k).to_list()


# Stage 3: rerank the merged candidates. Question and text are read together.
def rerank(query, chunks, top_n=5):
    if not chunks:
        return []
    scores = reranker().predict([(query, c["text"]) for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_n]]


# On the evaluation questions, meaning alone was as good as the full chain and roughly ten times faster.
def retrieve(query, top_k=CANDIDATES, rerank_top=5, how=None):
    if (how or SEARCH) == "meaning":
        return vector_search(query, rerank_top)
    by_words = keyword_index().search(query, top_k)      # Stage 1A
    by_meaning = vector_search(query, top_k)             # Stage 1B
    merged = fuse(by_words, by_meaning)                  # Stage 2
    return rerank(query, merged[:top_k], top_n=rerank_top)  # Stage 3


# Turn retrieved chunks into a context string for the LLM
def format_context(chunks):
    context = ""
    for i, chunk in enumerate(chunks, 1):
        context += f"[Source {i}: {chunk['source']} | {chunk['title'][:60]}]\n"
        context += f"{chunk['text']}\n\n"
    return context.strip()


if __name__ == "__main__":
    test_queries = [
        "BMW electric vehicle strategy China",
        "BMW competitors Tesla BYD threat",
        "BMW revenue profit financial results",
        "BMW autonomous driving technology",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        chunks = retrieve(query, top_k=10, rerank_top=3)
        for i, c in enumerate(chunks, 1):
            print(f" {i}. [{c['source']}] {c['title'][:65]}")