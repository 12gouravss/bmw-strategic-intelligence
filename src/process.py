import json
import re
import hashlib
import numpy as np
import lancedb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


DATA_DIR = Path("./data")
DB_DIR = Path("./db")
DB_DIR.mkdir(exist_ok=True)

EMBED_MODEL = "BAAI/bge-m3"
CHUNK_SIZE = 50
DEDUP_THRESHOLD = 0.92


# Stage 1: Load the raw collected articles
def load_articles():
    with open(DATA_DIR / "articles.json") as f:
        articles = json.load(f)
    print(f"Loaded {len(articles)} articles")
    return articles


# Stage 2: Clean the text
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"<[^>]+>", "", text)      # remove HTML tags
    text = re.sub(r"\s+", " ", text)         # collapse whitespace
    return text.strip()


# Stage 3: Split each article into smaller chunks
def chunk_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    # Short article fits in one chunk
    if len(words) < chunk_size:
        return [text] if len(words) >= 5 else []
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.split()) >= 5:
            chunks.append(chunk)
    return chunks


# Stage 4: Turn all articles into clean, chunked records- 
# I've kept as title+text for better chunk richer for both keyword and semantic search
def process_articles(articles):
    chunks = []
    for article in articles:
        title = clean_text(article.get("title", ""))
        text = clean_text(article.get("text", ""))
        full = (title + ". " + text).strip()
        if len(full.split()) < 5:
            continue

        for i, chunk in enumerate(chunk_text(full)):
            chunk_id = hashlib.md5(chunk.encode()).hexdigest()[:12]
            chunks.append({
                "id": chunk_id,
                "article_id": article["id"],
                "source": article.get("source", ""),
                "title": title,
                "url": article.get("url", ""),
                "published": article.get("published", ""),
                "chunk_idx": i,
                "text": chunk
            })

    # Remove exact duplicate chunks by id
    seen = set()
    unique = []
    for c in chunks:
        if c["id"] not in seen:
            seen.add(c["id"])
            unique.append(c)
    return unique


# Stage 5: Embed each chunk into a vector
def embed_chunks(chunks):
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True   # needed for cosine similarity
    )
    return embeddings


# Stage 6: Remove near-duplicate chunks using embedding similarity
def semantic_dedupe(chunks, embeddings, threshold=DEDUP_THRESHOLD):
    # Embeddings are normalized, so dot product = cosine similarity
    keep_indices = []
    kept_vectors = []
    for i, emb in enumerate(embeddings):
        is_duplicate = False
        for vec in kept_vectors:
            if float(np.dot(emb, vec)) > threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep_indices.append(i)
            kept_vectors.append(emb)

    deduped_chunks = [chunks[i] for i in keep_indices]
    deduped_emb = embeddings[keep_indices]
    print(f"Removed {len(chunks) - len(deduped_chunks)} duplicate chunks")
    return deduped_chunks, deduped_emb


# Stage 7: Save chunks as a JSON backup (used by BM25 later)
def save_chunks(chunks):
    with open(DATA_DIR / "chunks.json", "w") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)


# Stage 8: Store chunks and their vectors in LanceDB in list for single search
def store_in_lancedb(chunks, embeddings):
    db = lancedb.connect(str(DB_DIR / "bmw_intel"))

    records = []
    for chunk, emb in zip(chunks, embeddings):
        record = dict(chunk)
        record["vector"] = emb.tolist()
        records.append(record)

    # mode="overwrite" replaces the table if it already exists
    db.create_table("bmw_chunks", data=records, mode="overwrite")


# To Run the full processing pipeline in order
def process_all():
    articles = load_articles()                          # Stage 1
    chunks = process_articles(articles)                 # Stage 2-4
    embeddings = embed_chunks(chunks)                   # Stage 5
    chunks, embeddings = semantic_dedupe(chunks, embeddings)  # Stage 6
    save_chunks(chunks)                                 # Stage 7
    store_in_lancedb(chunks, embeddings)               # Stage 8
    print(f"Done. {len(chunks)} chunks stored, dim={embeddings.shape[1]}")


if __name__ == "__main__":
    process_all()