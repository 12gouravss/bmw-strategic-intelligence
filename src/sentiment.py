import html
import os
import sys
sys.path.append(".")

import json
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("./data")
MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")


# Word lists used for fast keyword-based scoring
POSITIVE_WORDS = {
    "growth", "record", "profit", "success", "innovation", "lead", "strong",
    "milestone", "expansion", "breakthrough", "surge", "gain", "win", "rise",
    "boost", "improve", "advance", "achievement", "leading", "robust"
}
NEGATIVE_WORDS = {
    "decline", "warning", "loss", "threat", "risk", "fall", "drop", "weak",
    "cut", "challenge", "concern", "struggle", "pressure", "slump", "crisis",
    "lawsuit", "recall", "delay", "tumble", "plunge", "margin"
}


# Stage 1: Score a single piece of text from -1 (negative) to +1 (positive)
def score_text(text):
    words = text.lower().split()
    pos = sum(1 for w in words if w in POSITIVE_WORDS)
    neg = sum(1 for w in words if w in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def score_articles(articles):
    """The word list, or with TONE=model the trained model, which reads only the headline because it learned from single sentences."""
    if os.getenv("TONE") == "model":
        from tone.read import scores
        return scores([html.unescape(a.get("title", "")) for a in articles])
    return [score_text(a.get("title", "") + " " + a.get("text", "")) for a in articles]


# Stage 2: Compute quantitative sentiment across all articles
def compute_sentiment():
    articles = json.load(open(DATA_DIR / "articles.json"))

    scores = score_articles(articles)
    by_source = defaultdict(list)
    for a, score in zip(articles, scores):
        by_source[a.get("source", "unknown")].append(score)

    avg = sum(scores) / len(scores) if scores else 0
    normalised = (avg + 1) / 2   # convert -1..1 range to 0..1 for the gauge

    # Count how many articles fall into each band
    positive = sum(1 for s in scores if s > 0.1)
    negative = sum(1 for s in scores if s < -0.1)
    neutral = len(scores) - positive - negative

    source_sentiment = {src: sum(v) / len(v) for src, v in by_source.items()}

    return {
        "overall_score": round(normalised, 3),
        "raw_avg": round(avg, 3),
        "positive_count": positive,
        "negative_count": negative,
        "neutral_count": neutral,
        "total": len(scores),
        "source_sentiment": source_sentiment,
        "label": "Positive" if avg > 0.1 else "Negative" if avg < -0.1 else "Mixed"
    }


# Stage 3: Compare how BMW talks about itself vs how independent news sees it
def compare_official_vs_independent():
    articles = json.load(open(DATA_DIR / "articles.json"))

    official_scores = []
    independent_scores = []

    for a, score in zip(articles, score_articles(articles)):
        source = a.get("source", "")

        if "bmw-official" in source:
            official_scores.append(score)
        else:
            independent_scores.append(score)

    def avg(scores):
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    official_avg = avg(official_scores)
    independent_avg = avg(independent_scores)
    gap = round(official_avg - independent_avg, 3)

    # Interpret the gap
    if gap > 0.15:
        interpretation = "BMW's official messaging is notably more positive than independent coverage, suggesting the company may be emphasizing strengths while the market focuses on challenges."
    elif gap < -0.15:
        interpretation = "Independent news is more positive than BMW's official tone, suggesting the company is being cautious or conservative in its messaging."
    else:
        interpretation = "BMW's official messaging is broadly aligned with independent coverage, suggesting transparent and consistent communication."

    return {
        "official_avg": official_avg,
        "official_count": len(official_scores),
        "independent_avg": independent_avg,
        "independent_count": len(independent_scores),
        "gap": gap,
        "interpretation": interpretation
    }


# Stage 4: Qualitative sentiment summary using the LLM
def sentiment_summary():
    import ollama
    from src.retrieve import retrieve, format_context
    chunks = retrieve("BMW sentiment public opinion brand perception news", top_k=10, rerank_top=5)
    context = format_context(chunks)

    prompt = f"""Based on this BMW news context, summarise the current sentiment:
{context}

Provide:
1. Overall sentiment (Positive/Negative/Mixed)
2. What's driving positive sentiment (1 sentence)
3. What's driving negative sentiment (1 sentence)
Keep it under 100 words."""

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3}
    )
    return response["message"]["content"]


if __name__ == "__main__":
    result = compute_sentiment()
    print(json.dumps(result, indent=2))

    print("\nOfficial vs Independent:")
    print(json.dumps(compare_official_vs_independent(), indent=2))

    print("\nLLM Summary:")
    print(sentiment_summary())