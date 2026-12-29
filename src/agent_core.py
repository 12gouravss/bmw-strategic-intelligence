"""
Reflexive Strategic Agent — the core reasoning engine.

Implements the full agent workflow:
  Goal -> Plan -> Retrieve -> Analyze -> Assess Confidence
       -> (re-plan if unsure) -> Recommend -> Validate -> Present

Signature capabilities:
  1. Confidence-driven re-planning: the agent self-assesses whether it has
     enough evidence and searches again if confidence is below threshold.
  2. Self-validation: every recommendation is checked against evidence and
     flagged if unsupported, rather than presented as fact.
"""
import os
import sys
sys.path.append(".")

import json
import re
from functools import wraps

from src.tools.search_tool import search_tool
from src.tracing import note, step, traced_chat
from src.tools.analysis_tools import (
    analyze_risks_tool, analyze_opportunities_tool, analyze_trends_tool
)
from src.tools.validation_tool import (
    validate_recommendation_tool, assess_confidence_tool, contrarian_tool
)

MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")
CONFIDENCE_THRESHOLD = 70   # below this, the agent re-plans and searches again
MAX_RESEARCH_ROUNDS = 2     # safety cap on re-planning loops


def recorded(function):
    """Put everything a function does under one step."""
    @wraps(function)
    def inside(*args, **kwargs):
        with step(function.__name__):
            return function(*args, **kwargs)
    return inside


def _ask(prompt, system="You are a strategic intelligence agent.", temperature=0.2, name="ask"):
    """Plain LLM call helper."""
    response = traced_chat(
        name,
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": temperature}
    )
    return response["message"]["content"]


def _ask_json(prompt, system="Respond with valid JSON only.", temperature=0.2, name="ask"):
    """LLM call that parses JSON."""
    text = _ask(prompt, system, temperature, name)
    text = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# ─────────────────────────────────────────────────────────────
# STEP 1: PLAN — the agent plans its research before acting
# ─────────────────────────────────────────────────────────────
def make_plan(goal):
    """The agent reads the goal and writes an explicit research plan."""
    plan = _ask_json(
        f"""You are planning how to answer a strategic goal about BMW.

GOAL: {goal}

Create a research plan: what specific things do you need to investigate
to answer this well? List 2-3 focused search queries you will run.

Respond in JSON only:
{{"plan": "a 1-2 sentence summary of your approach",
  "searches": ["query 1", "query 2", "query 3"]}}""",
        system="You are a strategic planner. You think before acting. Respond with valid JSON only.",
        name="plan the searches"
    )
    if not plan:
        plan = {"plan": "Research the goal directly.", "searches": [goal]}
    return plan


# ─────────────────────────────────────────────────────────────
# STEP 2+3: RETRIEVE + ANALYZE — gather evidence and analyze it
# ─────────────────────────────────────────────────────────────
def gather_and_analyze(searches):
    """Run the planned searches and analyze the combined evidence."""
    all_context = ""
    all_chunks = []
    search_log = []

    for query in searches:
        with step("search", query=query):
            result = search_tool(query)
            note(results=result["num_results"], first=(result["chunks"] or [{}])[0].get("title"))
        all_context += f"\n\n--- Evidence for '{query}' ---\n{result['context']}"
        all_chunks.extend(result["chunks"])
        search_log.append({"query": query, "num_results": result["num_results"]})

    # Run the three analysis tools on the combined evidence
    risks = analyze_risks_tool(all_context)["result"]
    opportunities = analyze_opportunities_tool(all_context)["result"]
    trends = analyze_trends_tool(all_context)["result"]

    analysis = {
        "risks": risks.get("risks", []),
        "opportunities": opportunities.get("opportunities", []),
        "trends": trends.get("trends", [])
    }
    return all_context, all_chunks, search_log, analysis


# ─────────────────────────────────────────────────────────────
# STEP 5: RECOMMEND — generate recommendations from findings
# ─────────────────────────────────────────────────────────────
def make_recommendations(goal, analysis, context):
    """Generate recommendations grounded in the analyzed findings."""
    # Trim the analysis to avoid overwhelming the model (keep top items)
    trimmed = {
        "risks": analysis.get("risks", [])[:4],
        "opportunities": analysis.get("opportunities", [])[:4],
        "trends": analysis.get("trends", [])[:4]
    }
    findings_summary = json.dumps(trimmed, indent=2)

    recs = _ask_json(
        f"""Based on your analysis, recommend strategic actions for BMW.

GOAL: {goal}

YOUR ANALYSIS (risks, opportunities, trends):
{findings_summary}

Generate exactly 3 specific, actionable recommendations grounded in the analysis above.

Respond in JSON only, no other text:
{{"recommendations": [
  {{"action": "specific action 1", "rationale": "why, based on the findings"}},
  {{"action": "specific action 2", "rationale": "why, based on the findings"}},
  {{"action": "specific action 3", "rationale": "why, based on the findings"}}
]}}""",
        system="You are a strategic advisor. You MUST return exactly 3 recommendations as valid JSON. No markdown, no preamble, just the JSON object.",
        name="write recommendations"
    )

    # Robust extraction with fallback
    if recs and "recommendations" in recs and recs["recommendations"]:
        return recs["recommendations"]

    # Fallback: try a simpler text-based approach if JSON failed
    print("  [recommend] JSON failed, using text fallback...")
    text_answer = _ask(
        f"""Based on this analysis, give 3 strategic recommendations for BMW.

GOAL: {goal}
ANALYSIS: {findings_summary}

Format each as: ACTION: <action> | RATIONALE: <why>""",
        system="You are a strategic advisor. Give exactly 3 clear recommendations.",
        name="write recommendations as text"
    )

    # Parse the text fallback into recommendation dicts
    fallback_recs = []
    for line in text_answer.split("\n"):
        if "ACTION:" in line and "RATIONALE:" in line:
            parts = line.split("|")
            action = parts[0].replace("ACTION:", "").strip()
            rationale = parts[1].replace("RATIONALE:", "").strip() if len(parts) > 1 else ""
            fallback_recs.append({"action": action, "rationale": rationale})

    # Last resort: at least one recommendation from the raw text
    if not fallback_recs:
        fallback_recs = [{
            "action": "See analysis summary",
            "rationale": text_answer[:300]
        }]

    return fallback_recs[:3]


# ─────────────────────────────────────────────────────────────
# THE MAIN REFLEXIVE LOOP — ties it all together
# ─────────────────────────────────────────────────────────────
def run_reflexive_agent(goal, verbose=True):
    """Run the agent and record every step (see src/tracing.py)."""
    with step("agent run", goal=goal):
        result = _run_reflexive_agent(goal, verbose)
        note(rounds=len(result["rounds"]), confidence=result["overall_confidence"])
        return result


def _run_reflexive_agent(goal, verbose):
    """
    The full reflexive agent. Returns a complete trace of its reasoning:
    plan, searches, analysis, confidence assessments, re-planning,
    recommendations, and validation results.
    """
    trace = {
        "goal": goal,
        "rounds": [],
        "final_recommendations": [],
        "overall_confidence": 0
    }

    # ===== STEP 1: PLAN =====
    if verbose: print("[PLAN] Creating research plan...")
    plan = make_plan(goal)
    searches_to_run = plan["searches"]

    accumulated_context = ""
    accumulated_analysis = {"risks": [], "opportunities": [], "trends": []}
    all_chunks = []

    # ===== RESEARCH ROUNDS (with confidence-driven re-planning) =====
    for round_num in range(MAX_RESEARCH_ROUNDS):
        if verbose: print(f"\n[ROUND {round_num+1}] Searching: {searches_to_run}")

        # STEP 2+3: RETRIEVE + ANALYZE
        with step("research round", number=round_num + 1):
            context, chunks, search_log, analysis = gather_and_analyze(searches_to_run)
        accumulated_context += context
        all_chunks.extend(chunks)

        # Merge analysis findings
        for key in accumulated_analysis:
            accumulated_analysis[key].extend(analysis.get(key, []))

        # STEP 4: ASSESS CONFIDENCE (the reflexive core)
        if verbose: print(f"[ASSESS] Evaluating evidence sufficiency...")
        conf_result = assess_confidence_tool(goal, accumulated_context)["result"]
        confidence = conf_result.get("confidence", 60)
        sufficient = conf_result.get("sufficient", True)

        round_record = {
            "round": round_num + 1,
            "searches": search_log,
            "analysis": analysis,
            "confidence": confidence,
            "sufficient": sufficient,
            "gaps": conf_result.get("gaps", "none")
        }
        trace["rounds"].append(round_record)

        if verbose:
            print(f"[ASSESS] Confidence: {confidence}/100 | Sufficient: {sufficient}")

        # DECISION: enough evidence, or re-plan? (stricter — needs BOTH)
        if confidence >= CONFIDENCE_THRESHOLD and sufficient:
            if verbose: print(f"[DECISION] Confident AND sufficient. Proceeding to recommend.")
            break
        elif round_num < MAX_RESEARCH_ROUNDS - 1:
            # RE-PLAN: the agent admits a gap and searches again to fill it
            next_search = conf_result.get("next_search", "none")
            if next_search and next_search != "none":
                if verbose: print(f"[RE-PLAN] Gap found ({conf_result.get('gaps','')[:60]}). New search: {next_search}")
                searches_to_run = [next_search]
            else:
                if verbose: print(f"[DECISION] No specific gap to fill. Proceeding.")
                break
        else:
            if verbose: print(f"[DECISION] Max rounds reached. Proceeding with what's gathered.")
            break

    # ===== STEP 5: RECOMMEND =====
    if verbose: print(f"\n[RECOMMEND] Generating recommendations...")
    recommendations = make_recommendations(goal, accumulated_analysis, accumulated_context)

    # ===== STEP 6: VALIDATE (the second signature feature) =====
    if verbose: print(f"[VALIDATE] Checking each recommendation against evidence...")
    validated = []
    confidence_scores = []
    for rec in recommendations:
        rec_text = f"{rec.get('action','')} — {rec.get('rationale','')}"

        # Validate: is it supported by evidence?
        val = validate_recommendation_tool(rec_text, accumulated_context)["result"]

        # Contrarian: stress-test it with a counterargument
        if verbose: print(f"  - Validating + challenging: {rec.get('action','')[:45]}...")
        contra = contrarian_tool(rec_text, accumulated_context)["result"]

        validated.append({
            "action": rec.get("action", ""),
            "rationale": rec.get("rationale", ""),
            "verdict": val.get("verdict", "UNKNOWN"),
            "confidence": val.get("confidence", 50),
            "validation_reasoning": val.get("reasoning", ""),
            "counterargument": contra.get("counterargument", "N/A"),
            "key_risk": contra.get("key_risk", "N/A"),
            "blind_spot": contra.get("blind_spot", ""),
            "robustness": contra.get("robustness", "MODERATE")
        })
        confidence_scores.append(val.get("confidence", 50))
        if verbose:
            print(f"    → {val.get('verdict')} | Robustness: {contra.get('robustness')}")
    # ===== STEP 7: COMPUTE OVERALL CONFIDENCE =====
    overall = round(sum(confidence_scores) / len(confidence_scores)) if confidence_scores else 0

    trace["final_recommendations"] = validated
    trace["overall_confidence"] = overall
    trace["plan"] = plan

    if verbose:
        print(f"\n[DONE] Overall confidence: {overall}/100")

    return trace

# ─────────────────────────────────────────────────────────────
# AGENT-POWERED ANALYSIS — produces tab content autonomously
# Each runs the agent's plan→retrieve→analyze→validate flow,
# then formats the result to match what the dashboard expects.
# ─────────────────────────────────────────────────────────────

@recorded
def agent_analyze_section(goal, section_type, verbose=False):
    """
    Run the agentic process for one analysis section and return
    the findings in the dashboard's expected format.

    section_type: 'opportunities', 'risks', or 'trends'
    """
    if verbose: print(f"\n[AGENT] Autonomously analyzing: {section_type}")

    # STEP 1: Agent plans its own research
    plan = make_plan(goal)
    searches = plan["searches"]

    accumulated_context = ""
    all_chunks = []
    rounds_info = []

    # STEP 2-5: Research with confidence-driven re-planning
    for round_num in range(MAX_RESEARCH_ROUNDS):
        context, chunks, search_log, analysis = gather_and_analyze(searches)
        accumulated_context += context
        all_chunks.extend(chunks)

        conf = assess_confidence_tool(goal, accumulated_context)["result"]
        rounds_info.append({"round": round_num + 1, "confidence": conf.get("confidence", 60)})

        if conf.get("confidence", 60) >= CONFIDENCE_THRESHOLD and conf.get("sufficient"):
            break
        elif round_num < MAX_RESEARCH_ROUNDS - 1:
            nxt = conf.get("next_search", "none")
            if nxt and nxt != "none":
                searches = [nxt]
            else:
                break

    # STEP 6: Extract the specific section the agent found
    if section_type == "opportunities":
        data = analyze_opportunities_tool(accumulated_context)["result"]
        items = data.get("opportunities", [])
        # Map to dashboard format
        formatted = [{
            "title": it.get("title", ""),
            "description": it.get("title", ""),
            "impact_level": it.get("impact", "Medium"),
            "confidence": _impact_to_confidence(it.get("impact", "Medium")),
            "evidence": it.get("evidence", "")
        } for it in items]

    elif section_type == "risks":
        data = analyze_risks_tool(accumulated_context)["result"]
        items = data.get("risks", [])
        formatted = [{
            "title": it.get("title", ""),
            "category": "Strategic",
            "severity": it.get("severity", "Medium"),
            "confidence": _impact_to_confidence(it.get("severity", "Medium")),
            "evidence": it.get("evidence", "")
        } for it in items]

    elif section_type == "trends":
        data = analyze_trends_tool(accumulated_context)["result"]
        items = data.get("trends", [])
        formatted = [{
            "title": it.get("title", ""),
            "description": it.get("title", ""),
            "relevance": it.get("relevance", "Medium"),
            "evidence": it.get("evidence", "")
        } for it in items]
    else:
        formatted = []

    return {
        "type": section_type,
        "items": formatted,
        "sources": _extract_sources(all_chunks),
        "agent_rounds": rounds_info  # shows it was agent-produced
    }

@recorded
def agent_analyze_competitors(verbose=False):
    """Agentic competitor analysis — agent plans, researches, and synthesizes."""
    goal = "How is BMW positioned against Tesla, BYD, Mercedes, and Audi?"
    plan = make_plan(goal)
    searches = plan["searches"]

    accumulated_context = ""
    all_chunks = []

    for round_num in range(MAX_RESEARCH_ROUNDS):
        context, chunks, search_log, _ = gather_and_analyze(searches)
        accumulated_context += context
        all_chunks.extend(chunks)
        conf = assess_confidence_tool(goal, accumulated_context)["result"]
        if conf.get("confidence", 60) >= CONFIDENCE_THRESHOLD and conf.get("sufficient"):
            break
        elif round_num < MAX_RESEARCH_ROUNDS - 1:
            nxt = conf.get("next_search", "none")
            if nxt and nxt != "none":
                searches = [nxt]
            else:
                break

    answer = _ask(
        f"Based on this evidence, compare BMW against Tesla, BYD, Mercedes, and Audi. "
        f"Be specific about EV strategy and market position.\n\n{accumulated_context}",
        system="You are a competitive intelligence analyst.",
        name="compare competitors"
    )
    return {"type": "competitors", "answer": answer, "sources": _extract_sources(all_chunks)}


def agent_generate_recommendations(verbose=False):
    """Agentic recommendations — uses the FULL reflexive agent with validation + contrarian."""
    goal = "What strategic actions should BMW prioritize right now?"
    trace = run_reflexive_agent(goal, verbose=verbose)

    # Map the agent's validated recommendations to the dashboard format
    items = []
    for rec in trace["final_recommendations"]:
        items.append({
            "recommendation": rec.get("action", ""),
            "priority": "High" if rec.get("confidence", 0) >= 80 else "Medium",
            "supporting_evidence": [rec.get("rationale", ""), rec.get("validation_reasoning", "")],
            "expected_impact": {
                "revenue": "See analysis", "market": "See analysis", "customer": "See analysis"
            },
            "risk_assessment": {
                "financial": rec.get("key_risk", ""),
                "operational": rec.get("blind_spot", ""),
                "strategic": f"Robustness: {rec.get('robustness', 'MODERATE')}"
            }
        })
    return {"type": "recommendations", "items": items, "sources": []}

def _impact_to_confidence(level):
    """Convert High/Medium/Low to a confidence number for the dashboard bars."""
    return {"High": 85, "Medium": 65, "Low": 45}.get(level, 60)


def _extract_sources(chunks):
    """Pull source metadata from chunks for the dashboard's source links."""
    seen = set()
    sources = []
    for c in chunks:
        url = c.get("url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append({
                "title": c.get("title", ""),
                "url": url,
                "source": c.get("source", "")
            })
    return sources[:5]


if __name__ == "__main__":
    result = run_reflexive_agent("What should BMW do about the China market decline?")

    print("\n" + "="*60)
    print("AGENT REASONING TRACE")
    print("="*60)
    print(f"\nGOAL: {result['goal']}")
    print(f"\nPLAN: {result['plan']['plan']}")
    print(f"\nRESEARCH ROUNDS: {len(result['rounds'])}")
    for r in result["rounds"]:
        print(f"  Round {r['round']}: confidence {r['confidence']}/100, sufficient={r['sufficient']}")
    print(f"\nFINAL RECOMMENDATIONS (overall confidence {result['overall_confidence']}/100):")
    for i, rec in enumerate(result["final_recommendations"], 1):
        print(f"\n  {i}. {rec['action']}")
        print(f"     Verdict: {rec['verdict']} ({rec['confidence']}/100)")
        print(f"     Rationale: {rec['rationale'][:100]}")