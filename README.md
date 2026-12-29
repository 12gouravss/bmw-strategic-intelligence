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
   store and searches by meaning. A longer chain is also built in: BM25 keyword
   search and vector search, combined with Reciprocal Rank Fusion, then reranked
   with a cross-encoder (bge-reranker-v2-m3). I measured both, see
   [How good is the search?](#how-good-is-the-search)
4. **Analyse** (`analyze.py`, `sentiment.py`) — a retrieval-augmented generation
   step asks Qwen 2.5 14B to turn the retrieved evidence into opportunities,
   risks, trends and recommendations, with a lexicon-based sentiment score.

The agent (`agent_core.py`) runs this as a loop rather than a single pass. It
writes its own search queries, scores its confidence in what it found, re-plans
and searches once more when confidence is below 70, then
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
- Collection: requests, feedparser
- Tracing: OpenTelemetry (works with Langfuse and Jaeger)
- Interface: Gradio and Plotly

## Project structure

```
src/
  collect.py          Gather articles from the news sources
  process.py          Clean, chunk and deduplicate
  ranking.py          Keyword search and rank fusion, shared with the API
  retrieve.py         Search in LanceDB, with optional merging and reranking
  analyze.py          RAG analysis into opportunities, risks, recommendations
  sentiment.py        Sentiment by word list or trained model
  agent_core.py       The agent loop: query, confidence, re-plan, critique
  agent_team.py       The same as a team with LangGraph
  tracing.py          Records every step: time, tokens, results
  pipeline.py         Runs collect -> process -> analyse end to end
  dashboard.py        Gradio dashboard
  tools/
    search_tool.py
    analysis_tools.py
    validation_tool.py
evaluation/
  questions.json      81 questions with their right articles
  evaluate.py         Measures the search methods
  compare_agents.py   Single agent against the team
tone/
  train.py            Fine-tuning with LoRA and the comparison
  read.py             Reads the tone with the trained model
results/
  retrieval.json      Every answer of the last measurement
data/
  articles.json
  chunks.json
  analysis_results.json
db/bmw_intel/         LanceDB vector store (built on first run)
```

## How good is the search?

A wrong search leads to wrong advice, so I measured it. I wrote 81 questions about the saved articles: 66 with known right articles
(half use the words of the headline, half use other words) and 15 that the articles cannot answer.
I chose the settings on 27 questions and report the other 54 here. 44 of these have an answer.

| Search | Right article in the first 5 | On place 1 | MRR (95 % range) | nDCG@5 | Median time |
| --- | --- | --- | --- | --- | --- |
| Keywords (BM25), as it was before | 61% | 45% | 0.52 (0.38–0.66) | 0.48 | 1 ms |
| Keywords, with cleaned words | 70% | 57% | 0.62 (0.48–0.75) | 0.59 | under 1 ms |
| **Meaning (bge-m3)** | **91%** | **82%** | **0.85 (0.74–0.94)** | **0.83** | **0.2 s** |
| Keywords and meaning | 86% | 66% | 0.74 (0.61–0.85) | 0.73 | 0.2 s |
| Both and reranker, as it was before | 91% | 80% | 0.85 (0.75–0.94) | 0.82 | 3.7 s |
| Both and reranker, cleaned words | 89% | 80% | 0.84 (0.73–0.93) | 0.82 | 2.2 s |
| Both and reranker, 30 candidates | 95% | 80% | 0.85 (0.75–0.94) | 0.85 | 11.7 s |

**The simple search was as good as the long chain.** I had built keywords, meaning and a reranker together, because that is the usual advice.
Here, adding the keywords made the results worse, and the slow reranker only repaired that. The difference between the long chain and
meaning alone is 0.00 (range −0.05 to 0.06). So the agent now searches by meaning only. The long chain is still in the code (`how="both"`), and the saved analysis in the dashboard was made with it.

- **Other words are the hard part.** When a question uses other words than the headline, keywords found the article in 35% of cases, meaning in 83%.
- **Questions without an answer.** A minimum score of the reranker refused all 10, but also a third of the good questions. That is too strict, so I do not use it.
- **The API** in the cloud runs without a model and uses the keywords with cleaned words.

The numbers fit this set of about 400 articles, many of them only headlines. With more texts or product codes, keywords can help again.
The times come from GitHub's computers without a graphics card, and these are not all equally fast. All answers are in `results/retrieval.json`.

```
pip install -r requirements-dev.txt
python evaluation/evaluate.py --keyword     # the keyword methods, one second
python evaluation/evaluate.py               # all methods, downloads the models
```

On GitHub, start *Measure the search* under *Actions*. The tests stop a change that makes the keyword search clearly worse.

## What the agent does, step by step

Every run writes a record: each step with its time, its tokens and its result.

```
python -m src.tracing        # shows the newest run
```

I looked at one full run with a small model (Qwen2.5 3B) on a computer without a graphics card. It took 12 minutes, 14 model calls and 4 searches:

| Step | Share of the time |
| --- | --- |
| Arguing against its own recommendations | 29% |
| Checking the evidence for each recommendation | 24% |
| Risks, opportunities and trends | 25% |
| Judging its confidence | 9% |
| Writing recommendations | 7% |
| Searching | 5% |
| Planning | 2% |

So the agent spends more than half of its time checking its own three recommendations. That is where a faster setup would help most, not in the search.
This was measured before the search became simpler. The 14B model has other times.

The records follow the OpenTelemetry standard. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to send them to a tool such as Langfuse or Jaeger.

## Reading the tone of news with a fine-tuned model

The first version counted good and bad words. That goes wrong easily: "BMW profit down by a quarter" was good news, because of the word "profit".
So I trained a small language model (SmolLM2, 135 million numbers) with **LoRA** (`tone/train.py`). The model itself stays frozen,
and only a small addition learns: 0.3% of the numbers, a file of 1.9 MB, 35 minutes without a graphics card.

It learned from 2,948 sentences of the public Financial PhraseBank. 420 others chose the best training round. The final check used
843 sentences it had never seen, and 93 BMW headlines from this project:

| Method | F1 on 843 news sentences | F1 on 93 BMW headlines |
| --- | --- | --- |
| Counting words (before) | 0.42 | 0.43 |
| TF-IDF and logistic regression | 0.78 | 0.50 |
| **Small language model with LoRA** (SmolLM2 135M) | 0.85 | 0.70 |
| Larger model with LoRA (Qwen2.5 0.5B) | 0.89 | 0.80 |

F1 counts bad, neutral and good news equally. With 93 headlines it can be off by about 0.1.
I went through the labels of these headlines once. A second person has not checked them yet.

The larger model is better, but needs three times as long per text and 74 minutes of training. The project uses the small one,
and `tone/models/` holds both.

- Of the 43 headlines that were really good or bad news, the word list got 8 right and the trained model 32.
- It still makes typical mistakes. News about technology often sounds good to it, and it does not always understand who is meant:
  "Tesla faces new threats from BMW" was bad news for it.

```
pip install peft
python tone/read.py "BMW profit down by a quarter in Q1"
TONE=model python src/pipeline.py      # the dashboard uses the model instead of the word list
```

The training data may only be used without commercial purpose (CC BY-NC-SA 3.0), and so may the trained addition.
The word list stays the default, and the live demo still shows its result.

## A team instead of one agent

The strategy question goes to a small team, built with LangGraph and LangChain (`src/agent_team.py`):

```
planner → researchers → risks | opportunities | trends → judge → writer → checkers → result
              ↑                                            |        ↑          |
              └───────── something is missing ─────────────┘        └ rejected ┘
```

- Researchers, analysts and checkers can work at the same time.
- If a checker finds no evidence for a recommendation, the writer gets it back once, with the reason. The new version only
  replaces the old one if the evidence supports it better. Otherwise the old one stays and is marked as unsupported.
- The tests run the whole team with a stand-in for the model. One of them only passes if the three analysts really work at the same time.

I compared the team with the earlier single agent on three questions, with Qwen2.5 3B on computers without a graphics card:

| Question | Single agent | Team |
| --- | --- | --- |
| China | 4.0 min, 1 round | 12.4 min, 2 rounds |
| New electric cars | 8.8 min, 1 round | 7.0 min, 1 round |
| Hydrogen | 7.6 min, 2 rounds | 11.6 min, 2 rounds |

So the team was not faster there: the processor is already busy with one model call, and four at once slow each other down.
It should help where the model runs on a graphics card or a server, which I have not measured.
The small model also accepted all 18 recommendations, so it is too kind as a checker, and the rewriting only ran in the tests.
All numbers are in `results/agents.json`.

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
- Vector search with bge-m3, and a hybrid chain with BM25, Reciprocal Rank Fusion and a cross-encoder reranker, compared on 81 questions.
- Records of every agent step in the OpenTelemetry format.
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

- The default sentiment counts words, so it misses context. The trained model is better, but also makes mistakes.
- The analysis reflects whatever is in the news window collected; it is not a
  forecast.
- Running the full pipeline needs a local 14B model, which is heavy on an
  ordinary laptop. The cached results let you see the output without it.

## Notes

Everything runs on open-source models locally, so there are no commercial LLM
API keys or costs involved.
