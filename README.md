# BMW Strategic Intelligence Agent

An AI-powered Strategic Intelligence Agent that collects live information about BMW Group, analyses it autonomously, and generates evidence-based executive recommendations. The system answers the central question: *"If you were the CEO today, what would you do next and why?"*

This project was built for the NLP final examination at SRH University. It applies course concepts — text preprocessing, information retrieval, embeddings, vector databases, Retrieval-Augmented Generation, and large language models — to a real-world strategic decision-making problem, with an explicit agentic AI layer on top.

---

## What Makes This an Agent (Not Just RAG)

The professor's requirement was explicit: a basic RAG pipeline is not enough. The system must demonstrate autonomous agent behaviour:

```
Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate
```

This system meets that requirement. For every piece of strategic intelligence it produces:

1. The agent **plans its own research** — it writes its own search queries from the goal
2. The agent **retrieves autonomously** — it runs hybrid search with its own queries
3. The agent **self-assesses confidence** — it judges whether it has enough evidence
4. The agent **re-plans if unsure** — if confidence is below threshold, it identifies the gap, generates a new query, and searches again
5. The agent **recommends from evidence** — conclusions are grounded in retrieved facts
6. The agent **validates its own recommendations** — each is checked against evidence before presenting
7. The agent **challenges its own recommendations** — a contrarian critic argues against each one

You provide only a goal. The agent makes every other decision.

---

## Two-Level Agentic Architecture

The system uses two levels of agentic processing, matched to the type of output:

**Level 1 — Agentic Analysis** (Opportunities, Risks, Trends, Competitors)

```
make_plan(goal) → agent writes research plan + search queries
    ↓
search_tool(query) × N → hybrid retrieval on agent-generated queries
    ↓
analysis_tools(evidence) → structured risks / opportunities / trends
    ↓
assess_confidence_tool() → agent judges: do I have enough evidence?
    ↓ if confidence < 70:
    identify gap → generate new query → loop back
    ↓ if confident:
produce findings
```

**Level 2 — Full Reflexive Agent** (Recommendations, on-demand Reflexive Agent tab)

Everything in Level 1, plus:

```
make_recommendations(findings) → 3 grounded strategic actions
    ↓
validate_recommendation_tool() → SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED
    ↓
contrarian_tool() → devil's advocate argues against each recommendation
    ↓
overall_confidence = average(validation scores)
    ↓
present with full transparent reasoning
```

The distinction is deliberate: validation and contrarian critique are designed for proposed **actions** (recommendations). Opportunities and risks are **descriptions** — facts about the world, not actions to validate. Applying the same treatment to both would be logically forced.

---

## System Architecture

```
                          DATA SOURCES
   NewsAPI    Google News RSS    BMW Official    RSS Feeds    GDELT
       |              |                |              |          |
       +--------------+------+---------+--------------+-----------+
                             |
                             v
                   [ 1. COLLECTION ]   collect.py
                   20 broad queries covering all BMW topics
                   6 RSS feeds (EV + automotive industry)
                   BMW relevance filter on general feeds
                             |
                             v
                      articles.json   (1826 articles)
                             |
                             v
                   [ 2. PROCESSING ]   process.py
                   Clean → Chunk (50 words) → Embed → Semantic Dedupe
                             |
               +-------------+-------------+
               |                           |
               v                           v
         chunks.json                LanceDB vectors
         (text for BM25)            (1024-dim embeddings)
               |                           |
               +-------------+-------------+
                             |
                             v
                   [ 3. RETRIEVAL ]   retrieve.py  ← called by agent tools
                   Hybrid Search:
                   BM25 + Vector → RRF → Cross-Encoder Rerank
                             |
                             v
                   [ 4. AGENTIC ANALYSIS ]   agent_core.py + src/tools/
                   ┌─────────────────────────────────────────────┐
                   │  AGENT TOOLS:                               │
                   │  search_tool.py      → retrieval as tool    │
                   │  analysis_tools.py   → risk/opp/trend       │
                   │  validation_tool.py  → validate + contrarian│
                   └─────────────────────────────────────────────┘
                   Agent plans → searches → analyzes → assesses
                   confidence → re-plans if needed → recommends
                   → validates → challenges → reports
                             |
                             v
                   [ 5. SYNTHESIS ]   analyze.py (CEO Briefing)
                   Synthesizes the agentic findings into
                   an executive summary
                             |
                             v
                    analysis_results.json   (cached intelligence)
                             |
                             v
                   [ 6. DASHBOARD ]   dashboard.py
                   Gradio web app — all tabs show agent-produced content
                   Quick Refresh | Full Refresh | Reflexive Agent tab
```

The pipeline is orchestrated by `pipeline.py`, which calls the agent for each analysis section and caches the results. The dashboard displays the cached agentic output instantly.

---

## Data Flow

| Stage | Input | Output | What Happens |
|-------|-------|--------|--------------|
| Collection | Web sources | `articles.json` (1826 articles) | News fetched from 5 source types |
| Processing | `articles.json` | `chunks.json` + LanceDB (2001 chunks) | Cleaned, chunked, embedded, deduped |
| Agentic Analysis | LanceDB + chunks | `analysis_results.json` | Agent autonomously produces all intelligence |
| Dashboard | `analysis_results.json` | Web interface | Instant display of cached agentic results |

---

## The Agent Tools

Four dedicated tool files in `src/tools/`:

**`search_tool.py`**
Wraps hybrid retrieval as a single callable. The agent calls this with its own generated query and receives structured evidence (context string + raw chunks + source metadata).

**`analysis_tools.py`**
Three specialist analyzers: `analyze_risks_tool`, `analyze_opportunities_tool`, `analyze_trends_tool`. Each takes evidence context and returns structured JSON findings with title, severity/impact, and supporting evidence.

**`validation_tool.py`**
Three validation tools:
- `validate_recommendation_tool` — checks if a recommendation is SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED by the evidence, with confidence score and reasoning
- `assess_confidence_tool` — the agent assesses its own evidence sufficiency (0–100). The `sufficient` flag is enforced in code as `sufficient = confidence >= 70`, not trusted from the LLM, which prevents self-contradiction
- `contrarian_tool` — devil's advocate argues against each recommendation, rates robustness STRONG / MODERATE / WEAK

**`agent_core.py`**
The reflexive agent orchestrator. Implements the full Plan → Retrieve → Analyze → Assess → Re-plan → Recommend → Validate → Challenge workflow. Key parameters: `CONFIDENCE_THRESHOLD = 70`, `MAX_RESEARCH_ROUNDS = 2`.

---

## Technology Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| Language Model | Qwen 2.5 14B (via Ollama) | Open-source, local, strong JSON output |
| Embeddings | BAAI/bge-m3 (1024-dim) | Multilingual, handles long passages |
| Reranker | bge-reranker-v2-m3 | Cross-encoder precision, matched pair with bge-m3 |
| Vector Database | LanceDB | File-based, Apache Arrow, no server needed |
| Retrieval | Hybrid (BM25 + Vector + RRF + Reranker) | Keyword + semantic, fused and reranked |
| Agent Framework | Plain Python | No heavy framework, every decision explicit |
| Dashboard | Gradio | Fast, interactive, clean |

All models are open-source. No paid commercial LLM APIs are used.

---

## Hybrid Retrieval

Every agent search call runs:

1. **BM25** finds chunks sharing keywords with the query
2. **Vector search** finds chunks with similar meaning (cosine similarity over bge-m3 embeddings)
3. **Reciprocal Rank Fusion** merges the two rankings: score = 1/(k + rank), k=60
4. **Cross-encoder reranker** does a final precision pass on the top candidates

BM25 catches exact terms embeddings miss. Vector search catches paraphrased meaning BM25 misses. Combining both, then reranking, gives stronger retrieval than either alone.

---

## Design Decisions

**Why the agent generates its own queries.** In a plain RAG pipeline, the developer writes fixed queries. Here, the agent reads the goal and decides what to search. This is the core of autonomous behaviour — the agent controls its own information gathering.

**Why the confidence loop.** A single retrieval pass may return thin or tangential evidence. By self-assessing confidence and re-planning when unsure, the agent improves its evidence before committing to recommendations. This is bounded retry with graceful degradation: it tries to improve, caps at 2 rounds, and proceeds honestly with what it has.

**Why enforce `sufficient = confidence >= 70` in code.** The LLM was inconsistent — sometimes reporting 65 confidence but `sufficient: true`, or the reverse. Rather than trust the model to be self-consistent, the code enforces the rule. This is a key principle: validate and constrain LLM output in code wherever consistency matters.

**Why the contrarian tool.** A recommendation that is only validated (supported by evidence) is one-sided. The contrarian tool stress-tests each recommendation by arguing against it — surfacing risks, blind spots, and weaknesses. A recommendation that survives its own devil's advocate is more trustworthy. This is an adversarial self-critique layer, which is genuinely uncommon in student projects.

**Why two levels of agentic processing.** Validation and contrarian critique apply to proposed actions. Descriptions (competitive analysis, opportunity identification) are factual outputs that don't need to be "validated" in the same sense. The two-level design reflects a real distinction: validate what you plan to do, describe what you observe.

**Why hybrid search instead of semantic alone.** Pure semantic search misses exact keyword matches like model names, figures, or company names. Pure keyword search misses paraphrased meaning. Combining both then reranking gives the most reliable retrieval.

**Why chunk into 50 words.** News articles cover single ideas. Small chunks keep each one focused so retrieval returns precise evidence rather than tangentially related paragraphs.

**Why semantic deduplication.** News is syndicated — the same story appears under different headlines. Removing chunks more than 92% similar prevents the same fact from dominating the evidence context.

**Why cache the analysis.** Running the full agent loop on every dashboard load would take minutes. The pipeline runs once and caches results. The dashboard displays instantly, and refresh buttons (quick or full) rebuild the cache on demand.

**Why the CEO Briefing synthesizes rather than re-derives.** The CEO Briefing receives the already-computed opportunities, risks, and recommendations rather than independently querying. This is architecturally correct: the briefing should explicitly synthesize what the agent found, not re-invent it. Consistent synthesis is more trustworthy than independent re-derivation.

---

## Dashboard

Nine tabs, all showing agent-produced content:

- **Overview** — collection statistics, technology stack, strategic priority matrix (impact vs confidence)
- **Market Intelligence** — competitive position against Tesla, BYD, Mercedes, Audi; market trends
- **Opportunities** — growth opportunities with impact level, confidence score, evidence
- **Risks** — threats with severity, confidence, evidence
- **Sentiment** — overall gauge, article distribution, official vs independent comparison
- **Recommendations** — evidence-based recommendations with priority, impact, risk assessment, validation verdict
- **CEO Briefing** — executive summary synthesizing the agentic findings
- **Ask Intelligence** — live query: type a factual question, get a RAG-based answer in real time
- **Reflexive Agent** — on-demand: give the agent a goal, see the full transparent reasoning (plan, searches, confidence per round, validation verdicts, contrarian challenges)

Two refresh modes:
- **Quick Refresh** — re-runs LLM analysis on existing index. Fast. Use for demos.
- **Full Refresh** — re-collects from the web, re-embeds, re-analyzes. Use to update with latest news.

---

## Project Structure

```
ai-ceo-bmw/
  src/
    collect.py          Data collection (5 sources, 20 queries)
    process.py          Cleaning, chunking, embedding, indexing
    retrieve.py         Hybrid retrieval (BM25 + vector + RRF + reranker)
    analyze.py          RAG analysis functions + CEO briefing synthesis
    sentiment.py        Lexicon-based sentiment scoring and comparison
    pipeline.py         Orchestrates the full agentic pipeline
    dashboard.py        Interactive executive dashboard (Gradio)
    agent_core.py       Reflexive agent (plan → retrieve → analyze → validate)
    tools/
      search_tool.py      Retrieval as a callable agent tool
      analysis_tools.py   Risk / opportunity / trend analyzers
      validation_tool.py  Validation + confidence assessment + contrarian
  data/
    articles.json           Raw collected articles (1826)
    chunks.json             Processed text chunks (2001)
    analysis_results.json   Cached agentic intelligence
  db/
    bmw_intel/              LanceDB vector store
  .env                      NewsAPI key (not committed)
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

The dashboard opens at `http://localhost:7860`.

To re-analyse without re-collecting:
```bash
python src/pipeline.py --skip-collect
```

To re-analyse without re-collecting or re-embedding:
```bash
python src/pipeline.py --skip-collect --skip-process
```

---

## Company Selected

**BMW Group** — chosen for its rich strategic environment: the electric vehicle transition, competition from Chinese manufacturers (BYD, NIO), the China market decline, the Neue Klasse platform launch, autonomous driving partnerships, and ongoing financial margin pressures. This gives the agent meaningful, current, multi-dimensional intelligence to reason about.

---

## Results and Outcomes

### Data Collected

| Metric | Result |
|--------|--------|
| Total articles collected | 1826 |
| Knowledge chunks (after dedup) | 2001 |
| Duplicate chunks removed | 64 |
| Active data sources | 5 types |
| Source breakdown | Google News (1541), NewsAPI (236), BMW Official (23), GDELT (25), RSS (1) |

The expanded collection uses 20 broad queries covering all major BMW topics, ensuring the agent finds deep evidence for any question about China, EVs, competition, financial results, or strategy.

### Intelligence Generated (Agent-Produced)

All strategic intelligence is produced by the autonomous agent, not fixed queries:

| Output | Count | Method |
|--------|-------|--------|
| Strategic opportunities | 2 | Level 1 agentic |
| Strategic risks | 2 | Level 1 agentic |
| Market trends | 2 | Level 1 agentic |
| Competitive analysis | 1 | Level 1 agentic |
| Strategic recommendations | 3 | Level 2 full reflexive |
| Executive CEO briefing | 1 | Synthesis of agentic findings |

### Key Strategic Findings

The agent surfaced: expanding EV market share (BMW overtook Tesla in Germany), Rimac battery collaboration, China market decline and tariff risk, Middle East conflict impact on outlook. Recommendations focused on EV technology acceleration, market diversification, and supply chain resilience — all grounded in retrieved evidence.

### Sentiment Results

| Metric | Result |
|--------|--------|
| Overall sentiment | Mixed |
| Positive articles | ~61 |
| Negative articles | ~30 |
| Neutral articles | ~309 |
| Official vs independent gap | 0.042 (broadly aligned) |

### Agent Performance

| Metric | Typical Result |
|--------|----------------|
| Research rounds before proceeding | 1–2 |
| Confidence on specific questions | 75–85/100 |
| Confidence on broad questions | 65/100 (honest — evidence is thinner) |
| Recommendation validation verdicts | SUPPORTED or PARTIALLY_SUPPORTED |
| Robustness ratings | MODERATE to STRONG on grounded recommendations |

The agent is calibrated: it reports higher confidence when evidence is deep and specific, lower when evidence is thin or the question is broad. This is the honest behaviour of a well-designed decision-support system.

---

## Course Connections

| Course Topic | Where Used |
|---|---|
| Tokenization (Week 1) | text.split() for chunking, BM25 token matching |
| TF-IDF (Week 1) | BM25 is TF-IDF + length normalization + saturation |
| Word Embeddings (Week 2) | bge-m3 is the transformer evolution of Word2Vec |
| NER (Week 2) | Natural extension — not yet implemented |
| FFNN / Transformers (Week 3–4) | bge-m3, reranker, and Qwen are all transformers |
| RAG (Week 4) | The core architecture for all analysis |
| Agentic AI (new requirement) | Full autonomous loop in agent_core.py |

---

*BMW Strategic Intelligence Agent — NLP Final Project, SRH University*
