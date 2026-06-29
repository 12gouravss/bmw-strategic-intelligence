import sys
sys.path.append(".")

import json
import time
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("./data")


# It collects -> process -> analyze -> cache.
# skip_collect / skip_process - let you reuse existing data for faster re-runs.
def run_pipeline(skip_collect=False, skip_process=False):
    start = time.time()

    # Stage 1: Collect live data
    if not skip_collect:
        print("[1/4] Collecting data")
        from src.collect import collect_all
        collect_all()
    else:
        print("[1/4] Skipped collection (using existing articles.json)")

    # Stage 2: Clean, chunk, embed, and index
    if not skip_process:
        print("[2/4] Processing and indexing")
        from src.process import process_all
        process_all()
    else:
        print("[2/4] Skipped processing (using existing index)")

    # Stage 3: Run all strategic analyses (slowest stage - uses the LLM)
    print("[3/4] Running strategic analysis")
    from src.analyze import (
        analyze_opportunities, analyze_risks, analyze_trends,
        analyze_competitors, generate_recommendations, generate_ceo_briefing
    )
    from src.sentiment import compute_sentiment, sentiment_summary, compare_official_vs_independent

    # AGENT-POWERED analysis — each section produced by the autonomous agent
    from src.agent_core import agent_analyze_section

    print("  [agent] Producing opportunities autonomously...")
    opportunities = agent_analyze_section(
        "What are BMW's biggest strategic opportunities?", "opportunities")

    print("  [agent] Producing risks autonomously...")
    risks = agent_analyze_section(
        "What are BMW's most serious strategic risks?", "risks")

    print("  [agent] Producing trends autonomously...")
    trends = agent_analyze_section(
        "What are the key market and technology trends BMW must monitor?", "trends")

    # Competitors and recommendations now also agentic
    from src.agent_core import agent_analyze_competitors, agent_generate_recommendations

    print("  [agent] Producing competitors autonomously...")
    competitors = agent_analyze_competitors()

    print("  [agent] Producing recommendations autonomously (full reflexive agent)...")
    recommendations = agent_generate_recommendations()

    ceo_briefing = generate_ceo_briefing(
        opportunities=opportunities,
        risks=risks,
        recommendations=recommendations
    )

    results = {
        "opportunities":        opportunities,
        "risks":                risks,
        "trends":               trends,
        "competitors":          competitors,
        "recommendations":      recommendations,
        "ceo_briefing":         ceo_briefing,
        "sentiment":            compute_sentiment(),
        "sentiment_summary":    sentiment_summary(),
        "sentiment_comparison": compare_official_vs_independent(),
    }

    # Stage 4: Cache everything so the dashboard loads instantly
    print("[4/4] Caching results")
    results["generated_at"] = datetime.now().isoformat()
    with open(DATA_DIR / "analysis_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Done in {time.time() - start:.1f}s. Run: python src/dashboard.py")
    return results


if __name__ == "__main__":
    skip_collect = "--skip-collect" in sys.argv
    skip_process = "--skip-process" in sys.argv
    run_pipeline(skip_collect=skip_collect, skip_process=skip_process)