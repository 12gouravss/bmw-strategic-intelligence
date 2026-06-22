# BMW Strategic Intelligence Agent

An AI-powered Strategic Intelligence Agent that collects live information about BMW Group, analyses it, and generates evidence-based executive recommendations. The system answers the central question: *"If you were the CEO today, what would you do next and why?"*

This project was built for the NLP final examination. It applies the concepts covered during the course — text preprocessing, information retrieval, embeddings, vector databases, Retrieval-Augmented Generation (RAG), and large language models — to a real-world strategic decision-making problem.

---

## What the System Does

The agent runs a full pipeline that turns raw news into strategic intelligence:

1. Collects live BMW news from multiple public sources
2. Cleans, chunks, and embeds the text into a searchable knowledge base
3. Retrieves the most relevant information for any strategic question using hybrid search
4. Reasons over the retrieved evidence with a local large language model
5. Generates structured opportunities, risks, trends, and recommendations
6. Presents everything in an interactive executive dashboard with live refresh

The goal is not to summarise information, but to transform it into actionable, evidence-backed decisions.

---

## System Architecture

```
                          DATA SOURCES
   NewsAPI    Google News    RSS Feeds    BMW Official    GDELT
       |           |             |             |            |
       +-----------+------+------+------+------+------------+
                          |
                          v
                  [ 1. COLLECTION ]   collect.py
                  Fetch news + remove exact duplicates
                          |
                          v
                   articles.json   (raw articles)
                          |
                          v
                  [ 2. PROCESSING ]   process.py
                  Clean -> Chunk (50 words) -> Embed -> Dedupe
                          |
              +-----------+-----------+
              |                       |
              v                       v
        chunks.json            LanceDB vectors
        (text for BM25)        (1024-dim embeddings)
              |                       |
              +-----------+-----------+
                          |
                          v
                  [ 3. RETRIEVAL ]   retrieve.py
                  Hybrid Search:
                  BM25 + Vector -> RRF -> Cross-Encoder Rerank
                          |
                          v
                  [ 4. ANALYSIS ]   analyze.py + sentiment.py
                  RAG with local Qwen 2.5 14B
                  Opportunities | Risks | Trends | Competitors
                  Recommendations | CEO Briefing | Sentiment
                          |
                          v
                analysis_results.json   (cached intelligence)
                          |
                          v
                  [ 5. DASHBOARD ]   dashboard.py
                  Gradio web app + live refresh + live query
```

The whole pipeline is orchestrated by `pipeline.py`, which runs every stage in order and caches the final analysis so the dashboard loads instantly. A live refresh button in the dashboard can re-run the entire pipeline on demand and update every tab without a restart.

---

## Data Flow

| Stage | Input | Output | Purpose |
|-------|-------|--------|---------|
| Collection | Web sources | `articles.json` | Raw collected news |
| Processing | `articles.json` | `chunks.json` + LanceDB | Cleaned, chunked, embedded knowledge |
| Analysis | LanceDB + chunks | `analysis_results.json` | Cached strategic intelligence |
| Dashboard | `analysis_results.json` | Web interface | Executive presentation |

The text and the vectors are stored separately on purpose. `chunks.json` holds the raw text used by BM25 keyword search, while LanceDB stores the 1024-dimensional embeddings used by semantic search. Both reference the same chunks through a shared ID, which is what makes hybrid search possible.

---

## Technology Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| Language Model | Qwen 2.5 14B (via Ollama) | Open-source, runs locally, strong reasoning |
| Embeddings | BAAI/bge-m3 (1024-dim) | Multilingual, handles long passages |
| Reranker | bge-reranker-v2-m3 | Cross-encoder precision pass after retrieval |
| Vector Database | LanceDB | File-based, no server needed, Apache Arrow |
| Retrieval | Hybrid Search (BM25 + Vector + RRF + Reranker) | Combines keyword and semantic matching |
| Orchestration | Plain Python | No heavy framework, every step explicit |
| Dashboard | Gradio | Fast, interactive, clean for executives |

All models are open-source or freely accessible. No paid commercial LLM APIs are used as the reasoning engine, in line with the project requirements.

---

## The AI Pipeline (RAG)

For every strategic question, the system:

1. **Retrieves** the most relevant chunks via hybrid search
2. **Augments** the prompt with that retrieved context
3. **Generates** an answer grounded only in the retrieved evidence

This keeps the model factual — it answers from the actual collected news, not from training memory, which is why recommendations are specific to BMW's current situation and cite real sources.

### Hybrid Retrieval in Detail

1. BM25 finds chunks sharing keywords with the query
2. Vector search finds chunks with similar meaning (cosine similarity over embeddings)
3. Reciprocal Rank Fusion merges the two rankings
4. A cross-encoder reranker does a final precision pass

BM25 catches exact terms embeddings miss; vector search catches paraphrased meaning BM25 misses. Combining them is more reliable than either alone.

---

## Design Decisions

**Why hybrid search instead of semantic search alone.** Pure semantic search misses exact keyword matches like model names or figures. Pure keyword search misses paraphrased meaning. Combining both, then reranking, gives the strongest retrieval.

**Why chunk into small pieces.** News articles are short and cover single ideas. Chunking into roughly 50-word pieces keeps each chunk focused, so retrieval returns precise evidence.

**Why semantic deduplication.** News is often syndicated, so the same story appears under different headlines. Removing chunks more than 92% similar prevents the same fact from dominating the evidence.

**Why a local LLM (Qwen 2.5 14B).** Running locally via Ollama keeps the system self-contained, avoids paid APIs, and satisfies the open-source requirement. The 14B size gives strong reasoning while fitting in memory.

**Why cache the analysis.** Running the LLM on every interaction would be slow. The pipeline runs all analyses once and caches them, so the dashboard loads instantly. A live refresh button re-runs the pipeline on demand.

**Why separate text and vectors.** Text lives in JSON for keyword search and inspection; embeddings live in LanceDB because numerical arrays are far more efficient there than in a text file.

---

## Dashboard Features

- **Overview** — collection statistics, technology stack, and a strategic priority matrix (impact vs confidence)
- **Market Intelligence** — competitive position against Tesla, BYD, Mercedes, Audi, plus market trends
- **Opportunities** — growth opportunities with impact level and confidence scores
- **Risks** — threats with category, severity, and confidence
- **Sentiment** — overall sentiment gauge, article distribution, and an official-versus-independent comparison
- **Recommendations** — evidence-based recommendations with priority, expected impact, and risk assessment
- **CEO Briefing** — an executive summary: what happened, why it matters, what to do next
- **Ask Intelligence** — a live query interface that runs the full RAG pipeline in real time
- **Full Live Refresh** — a button that re-collects, re-analyses, and updates every tab on demand

---

## Project Structure

```
ai-ceo-bmw/
  src/
    collect.py      Data collection from public sources
    process.py      Cleaning, chunking, embedding, indexing
    retrieve.py     Hybrid retrieval (BM25 + vector + reranker)
    analyze.py      RAG analysis and recommendations
    sentiment.py    Sentiment scoring and comparison
    pipeline.py     Orchestrates the full pipeline
    dashboard.py    Interactive executive dashboard
  data/
    articles.json          Raw collected articles
    chunks.json            Processed text chunks
    analysis_results.json  Cached strategic intelligence
  db/
    bmw_intel/      LanceDB vector store
  .env              NewsAPI key (not committed)
  README.md
```

---

## How to Run

```bash
# 1. Pull the language model
ollama pull qwen2.5:14b

# 2. Install dependencies
pip install requests beautifulsoup4 feedparser sentence-transformers \
            lancedb pyarrow ollama gradio plotly pandas tqdm \
            python-dotenv rank-bm25

# 3. Run the full pipeline (collect, process, analyse, cache)
python src/pipeline.py

# 4. Launch the dashboard
python src/dashboard.py
```

The dashboard opens at `http://localhost:7860`. To re-analyse without re-collecting data, run `python src/pipeline.py --skip-collect`.

---

## Company Selected

This implementation focuses on **BMW Group**, an automotive and luxury vehicle manufacturer. BMW was chosen for its rich strategic environment — the electric vehicle transition, competition from Chinese manufacturers, the China market, autonomous driving partnerships, and ongoing financial pressures — which gives the agent meaningful opportunities, risks, and trends to reason about.

---

## Results & Outcomes

This section summarises what the system actually produced on the BMW Group dataset.

### Data Collected

| Metric | Result |
|--------|--------|
| Total articles collected | 400 |
| Knowledge chunks created | 490 |
| Active data sources | 4 |
| Source breakdown | Google News (277), NewsAPI (105), BMW Official (17), RSS electric-cars (1) |

The collection comfortably exceeds the requirement of 100+ documents from 3+ sources. Both BMW's own press releases and independent news outlets are represented, giving the system the company's voice and the market's view.

### Intelligence Generated

From the 490 chunks, the system produced a full set of structured strategic intelligence:

| Output | Count |
|--------|-------|
| Strategic opportunities (with impact + confidence) | 3 |
| Strategic risks (with category + severity + confidence) | 3 |
| Market trends (with relevance + evidence) | 3 |
| Evidence-based recommendations (with impact + risk assessment) | 3 |
| Competitive position analysis | 1 |
| Executive CEO briefing | 1 |

Each opportunity, risk, and recommendation is backed by evidence drawn from the retrieved articles, and every section links to its source articles for verification.

### Key Strategic Findings for BMW

The system surfaced a clear strategic picture: BMW faces strong opportunities in electric-vehicle growth and the Indian market, while contending with serious headwinds in China. Typical findings included growth opportunities such as Indian market expansion and the Neue Klasse electric platform, set against risks such as the China market decline, intensifying competition from BYD, and margin pressure. The competitive analysis positioned BMW against Tesla, BYD, Mercedes, and Audi, and the recommendations focused on accelerating EV investment while managing the China exposure.

### Sentiment Results

| Metric | Result |
|--------|--------|
| Overall sentiment | Mixed |
| Positive articles | 61 |
| Negative articles | 30 |
| Neutral articles | 309 |
| Official vs independent gap | 0.042 (broadly aligned) |

The sentiment is mixed, reflecting positive EV and Neue Klasse coverage offset by concerns over China and margins. The small gap of 0.042 between BMW's official messaging and independent coverage indicates broadly transparent and consistent communication, rather than significant spin.

### What Was Achieved

The project delivers a complete, working Strategic Intelligence Agent that collects live data, builds a searchable knowledge base, retrieves relevant evidence with hybrid search, reasons over it with a local open-source model, and presents evidence-based recommendations in an interactive dashboard. It answers the central question — "If you were the CEO today, what would you do next and why?" — with traceable, evidence-backed intelligence rather than unsupported claims, and it can be refreshed on demand to reflect the latest news.
