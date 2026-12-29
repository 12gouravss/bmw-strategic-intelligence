# BMW Strategic Intelligence Agent

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-blue)](https://gouravss-bmw-strategic-intelligence.hf.space/)
![CI](https://github.com/12gouravss/bmw-strategic-intelligence/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://gouravss-bmw-strategic-intelligence.hf.space/

An AI agent that reads live news about the BMW Group, analyses it, and produces
evidence-based recommendations for the question a strategy team actually asks:
*"If you were the CEO today, what would you do next, and why?"*

Everything runs on open-source models and local inference, with no paid LLM API.

## Demo

![Dashboard demo](assets/demo.gif)

## What it produces

From 1,826 collected news articles, the agent generates:

- A CEO briefing that summarises BMW's current strategic position.
- Three concrete recommendations, each backed by the articles it drew from.
- Opportunities, risks and market trends it found in the news.
- A competitive analysis and a sentiment view over time.

This repository and the live demo hold a smaller, saved set of about 400 articles, so the dashboard shows a lower number.

The answers are grounded in retrieved sources, not the model's memory, so each
recommendation can be traced back to the evidence behind it.

## Running it

The dashboard can open in two ways.

**View the cached results (no model needed).** The last analysis is saved in
`data/analysis_results.json`, so you can launch the dashboard and browse every
tab without running the language model:

```
pip install -r requirements.txt
python src/dashboard.py
```

Then open http://localhost:7860.

**Run the full pipeline.** This re-collects the news and regenerates the
analysis, and needs Ollama with the Qwen 2.5 14B model pulled locally:

```
ollama pull qwen2.5:14b
python src/pipeline.py        # collect -> process -> analyse
python src/dashboard.py
```

A NewsAPI key goes in a `.env` file (not committed):

```
NEWSAPI_KEY=your_key_here
```

## How it works

![Architecture](assets/architecture.png)

The pipeline runs in four stages, then the agent sits on top of them.

1. **Collect** (`collect.py`) — pulls articles from NewsAPI, Google News RSS,
   the BMW site, industry RSS feeds and GDELT.
2. **Process** (`process.py`) — cleans the text, splits it into 50-word chunks,
   and removes near-duplicates (chunks more than 92% similar are dropped). 1,826
   articles become about 2,001 unique chunks.
3. **Retrieve** (`retrieve.py`) — embeds the chunks with bge-m3 into a LanceDB
   store, and answers a query with hybrid retrieval: BM25 keyword search and
   vector search, combined with Reciprocal Rank Fusion, then reranked with a
   cross-encoder (bge-reranker-v2-m3) so the most relevant evidence rises to the
   top.
4. **Analyse** (`analyze.py`, `sentiment.py`) — a retrieval-augmented generation
   step asks Qwen 2.5 14B to turn the retrieved evidence into opportunities,
   risks, trends and recommendations, with a lexicon-based sentiment score.

The agent (`agent_core.py`) runs this as a loop rather than a single pass. It
writes its own search queries, scores its confidence in what it found, re-plans
and searches again (up to two more rounds) when confidence is below 70, then
validates each recommendation and runs a contrarian critique against its own
conclusions before presenting them.

## Data sources

NewsAPI, Google News RSS, the BMW Group official site, EV and automotive
industry RSS feeds, and GDELT.

## Tech stack

- Language model: Qwen 2.5 14B via Ollama (local)
- Embeddings: bge-m3 (1024-dim); reranker: bge-reranker-v2-m3
- Vector store: LanceDB; keyword search: rank-bm25
- sentence-transformers, ollama
- Collection: requests, beautifulsoup4, feedparser, pandas
- Interface: Gradio and Plotly

## Project structure

```
src/
  collect.py          Gather articles from the news sources
  process.py          Clean, chunk and deduplicate
  retrieve.py         Embeddings, LanceDB, hybrid retrieval and reranking
  analyze.py          RAG analysis into opportunities, risks, recommendations
  sentiment.py        Lexicon-based sentiment scoring
  agent_core.py       The agent loop: query, confidence, re-plan, critique
  pipeline.py         Runs collect -> process -> analyse end to end
  dashboard.py        Gradio dashboard
  tools/
    search_tool.py
    analysis_tools.py
    validation_tool.py
data/
  articles.json
  chunks.json
  analysis_results.json
db/bmw_intel/         LanceDB vector store (built on first run)
```

## Results

| Metric | Value |
| --- | --- |
| Articles collected | 1,826 |
| Unique chunks after deduplication | 2,001 |
| Opportunities identified | 2 |
| Risks identified | 2 |
| Market trends identified | 2 |
| Competitive analyses | 1 |
| Strategic recommendations | 3 |
| CEO briefings | 1 |
| Dashboard tabs | 9 |

### Example output

A sample of what the agent produced on the collected news:

- **CEO briefing (opening):** BMW Group reported a 37% profit increase in 2024, driven
  by strong sales in its core business, but faced a 15% year-on-year decline in
  third-quarter net profit due to intensifying competition from Chinese automakers and
  weakening sales in China.
- **Top recommendation:** Accelerate the development and launch of dedicated EV platforms
  and models for the China and India markets, supported by the EV-share and penetration
  trends found in the news.
- **Answer to "what is BMW's current EV strategy":** a dedicated EV platform, stronger
  global and digital marketing, competitive positioning against Chinese automakers, more
  affordable EV models, and a strategic recalibration toward EV infrastructure.

## What I built

- A multi-source news collection pipeline (NewsAPI, Google News, GDELT, RSS feeds and the BMW site).
- Text cleaning, 50-word chunking and semantic deduplication of near-identical content.
- Hybrid retrieval combining BM25 keyword search and bge-m3 vector search, fused with Reciprocal Rank Fusion and reranked with a cross-encoder.
- A retrieval-augmented analysis layer that turns evidence into opportunities, risks and recommendations using a local Qwen 2.5 14B model.
- An agent loop with confidence-based re-planning and a contrarian self-critique.
- A nine-tab Gradio dashboard that presents the findings.
- Packaged it as a deployable service: FastAPI, Docker, GitHub Actions CI, MLflow tracking, and an AWS App Runner deploy.

## From prototype to service (API, Docker, CI/CD, AWS)

The agent above is the prototype. It is also packaged as a deployable service so it can run as production software, not just a notebook.

- **API** — a FastAPI app (`api/`) exposes the results and the ask flow over HTTP: `/health`, `/analysis`, `/analysis/{section}` and `POST /ask`.
- **Pluggable model backend** — the `LLM_BACKEND` environment variable selects `mock` (no model, used in the cloud and in tests), `ollama` (the local Qwen 2.5 14B) or `openai` (a hosted API). The same code runs cheaply in the cloud or at full power locally.
- **Docker** — `Dockerfile` builds a small image that runs the API the same way everywhere.
- **CI** — GitHub Actions (`.github/workflows/ci.yml`) runs the tests and builds the image on every push.
- **Experiment tracking** — `scripts/track_experiment.py` logs retrieval runs (parameters and metrics) to MLflow.
- **Deployment** — the deploy workflow pushes the image to Amazon ECR and AWS App Runner serves it. See `DEPLOYMENT.md`.

```
pip install -r requirements-api.txt
uvicorn api.main:app --reload        # then open http://127.0.0.1:8000/docs

# or with Docker
docker build -t bmw-intel-api .
docker run -p 8000:8000 bmw-intel-api
```

## Limitations

- Sentiment is lexicon-based, so it misses sarcasm and context.
- The analysis reflects whatever is in the news window collected; it is not a
  forecast.
- Running the full pipeline needs a local 14B model, which is heavy on an
  ordinary laptop. The cached results let you see the output without it.

## Notes

Everything runs on open-source models locally, so there are no commercial LLM
API keys or costs involved.
