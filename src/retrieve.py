import json
import numpy as np
import lancedb
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

DB_DIR = Path("./db")
DATA_DIR = Path("./data")
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# Load models once when the module is imported (reused for every query)
embedder = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANK_MODEL)


# Load the chunked text (BM25 needs raw text, not vectors)
def load_chunks():
    with open(DATA_DIR / "chunks.json") as f:
        return json.load(f)


def build_bm25(chunks):
    tokenized = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenized) # improved version of TF-IDF


# Stage 1A: keyword search using BM25
def bm25_search(query, chunks, bm25, top_k=10):
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    scores = [max(s, 0) for s in scores]   # clamp negatives to 0

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(scores[i], chunks[i]) for i in ranked if scores[i] > 0]


# Stage 1B: VECTOR semantic search using vector similarity in LanceDB
def vector_search(query, top_k=10):
    query_vec = embedder.encode(query, normalize_embeddings=True).tolist()
    db = lancedb.connect(str(DB_DIR / "bmw_intel"))
    table = db.open_table("bmw_chunks")
    return table.search(query_vec).limit(top_k).to_list()


# Stage 2: merge the two rankings with Reciprocal Rank Fusion
def reciprocal_rank_fusion(bm25_results, vector_results, k=60):
    # RRF gives each result a score of 1/(k + rank). A chunk that ranks
    # well in both searches gets a higher combined score.
    scores = {}

    for rank, (_, chunk) in enumerate(bm25_results):
        doc_id = chunk["id"]
        if doc_id not in scores:
            scores[doc_id] = {"chunk": chunk, "rrf": 0.0}
        scores[doc_id]["rrf"] += 1.0 / (k + rank + 1)

    for rank, chunk in enumerate(vector_results):
        doc_id = chunk["id"]
        if doc_id not in scores:
            scores[doc_id] = {"chunk": chunk, "rrf": 0.0}
        scores[doc_id]["rrf"] += 1.0 / (k + rank + 1)

    ranked = sorted(scores.values(), key=lambda x: x["rrf"], reverse=True)
    return [r["chunk"] for r in ranked]


# Stage 3: RE-RANK(CROSS ENCODER) the fused candidates for final precision
def rerank(query, chunks, top_n=5):
    if not chunks:
        return []
    pairs = [(query, c["text"]) for c in chunks] #each (query, chunk) pair fed to the cross-encoder together.
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_n]]


# Full hybrid retrieval: BM25 + vector+ RRF +r erank
def retrieve(query, top_k=10, rerank_top=5):
    chunks = load_chunks()
    bm25 = build_bm25(chunks)

    bm25_results = bm25_search(query, chunks, bm25, top_k=top_k)   # Stage 1A
    vector_results = vector_search(query, top_k=top_k)            # Stage 1B
    fused = reciprocal_rank_fusion(bm25_results, vector_results)  # Stage 2
    final = rerank(query, fused[:top_k], top_n=rerank_top)        # Stage 3

    return final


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
            print(f"  {i}. [{c['source']}] {c['title'][:65]}")