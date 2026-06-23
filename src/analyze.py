import sys
sys.path.append(".")

import json
import re
import ollama
from src.retrieve import retrieve, format_context

MODEL = "qwen2.5:14b"


# Send a question + retrieved context to the LLM, return a text answer [heart of RAG - the model answers from the evidence rather than its memory.]
def ask_llm(question, context, temperature=0.3):
    prompt = f"""You are an AI Strategic Intelligence Advisor to the CEO of BMW Group.

CONTEXT FROM INTELLIGENCE DATABASE:
{context}

CEO QUESTION: {question}

Provide a concise, executive-level answer based ONLY on the context above.
Be direct, specific, and evidence-based."""

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature}
    )
    return response["message"]["content"]


# Same as ask_llm but forces structured JSON output and parses it
def ask_llm_json(question, context):
    prompt = f"""You are an AI Strategic Intelligence Advisor to BMW's CEO.

CONTEXT:
{context}

TASK: {question}

Respond ONLY with valid JSON. No markdown, no explanation, just the JSON."""

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2}
    )
    text = response["message"]["content"]

    # The model sometimes wraps JSON in markdown fences - strip them
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: grab the first {...} or [...] block in the text
        match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return None


# Keep the top 3 chunks as evidence sources for a result
def extract_sources(chunks):
    return [{
        "source": c.get("source", ""),
        "title":  c.get("title", "")[:80],
        "url":    c.get("url", "")
    } for c in chunks[:3]]


# Task 2: Opportunities (structured: impact + confidence + evidence)
def analyze_opportunities():
    query = "BMW growth opportunities new markets electric vehicle expansion partnerships India"
    chunks = retrieve(query, top_k=12, rerank_top=6)
    context = format_context(chunks)

    data = ask_llm_json(
        """Identify the top 3 strategic OPPORTUNITIES for BMW.
Return a JSON array where each object has:
{"title": "...", "description": "...", "impact_level": "High/Medium/Low",
 "confidence": 0-100, "evidence": "key fact from context"}
Return exactly 3 opportunities.""",
        context
    )

    # Fall back to plain text if the model didn't return valid JSON
    if not data:
        answer = ask_llm("What are BMW's top 3 strategic opportunities?", context)
        data = [{"title": "See analysis", "description": answer,
                 "impact_level": "N/A", "confidence": 0, "evidence": "See description"}]

    return {"type": "opportunities", "items": data, "sources": extract_sources(chunks)}


# Task 3: Risks (structured: category + severity + confidence)
def analyze_risks():
    query = "BMW risks threats competition regulatory challenges supply chain China decline"
    chunks = retrieve(query, top_k=12, rerank_top=6)
    context = format_context(chunks)

    data = ask_llm_json(
        """Identify the top 3 strategic RISKS facing BMW.
Return a JSON array where each object has:
{"title": "...", "category": "Competitive/Regulatory/Market/Supply Chain/Financial",
 "severity": "High/Medium/Low", "confidence": 0-100, "evidence": "key fact"}
Return exactly 3 risks.""",
        context
    )

    if not data:
        answer = ask_llm("What are BMW's top 3 strategic risks?", context)
        data = [{"title": "See analysis", "category": "Market",
                 "severity": "N/A", "confidence": 0, "evidence": answer}]

    return {"type": "risks", "items": data, "sources": extract_sources(chunks)}


# Task 4: Trends
def analyze_trends():
    query = "BMW technology trends electric autonomous software Neue Klasse future Qualcomm"
    chunks = retrieve(query, top_k=12, rerank_top=6)
    context = format_context(chunks)

    data = ask_llm_json(
        """Identify the top 3 technology/market TRENDS BMW must monitor.
Return a JSON array where each object has:
{"title": "...", "description": "...", "relevance": "High/Medium/Low", "evidence": "key fact"}
Return exactly 3 trends.""",
        context
    )

    if not data:
        answer = ask_llm("What are the key trends BMW must monitor?", context)
        data = [{"title": "See analysis", "description": answer,
                 "relevance": "N/A", "evidence": ""}]

    return {"type": "trends", "items": data, "sources": extract_sources(chunks)}


# Task 5: Evidence-based recommendations 
def generate_recommendations():
    query = "BMW strategic recommendations investment technology market India China EV"
    chunks = retrieve(query, top_k=15, rerank_top=8)
    context = format_context(chunks)

    data = ask_llm_json(
        """Generate exactly 3 evidence-based strategic recommendations for BMW's CEO.
Return a JSON array where each object has this EXACT structure:
{"recommendation": "...", "priority": "High/Medium/Low",
 "supporting_evidence": ["...", "...", "..."],
 "expected_impact": {"revenue": "...", "market": "...", "customer": "..."},
 "risk_assessment": {"financial": "...", "operational": "...", "strategic": "..."}}
Return exactly 3 recommendations.""",
        context
    )

    if not data:
        answer = ask_llm("Generate 3 strategic recommendations for BMW.", context)
        data = [{"recommendation": answer, "priority": "Medium",
                 "supporting_evidence": [], "expected_impact": {}, "risk_assessment": {}}]

    return {"type": "recommendations", "items": data, "sources": extract_sources(chunks)}


# Task 6: Competitive position 
def analyze_competitors():
    query = "BMW competitors Tesla BYD Mercedes Audi market share comparison EV"
    chunks = retrieve(query, top_k=12, rerank_top=6)
    context = format_context(chunks)
    answer = ask_llm(
        "How is BMW positioned against Tesla, BYD, Mercedes, and Audi? "
        "Compare EV strategy and market share. Be specific with evidence.",
        context
    )
    return {"type": "competitors", "answer": answer, "sources": extract_sources(chunks)}


# Task 7: CEO briefing 
# Stage 7: CEO briefing — synthesizes all other analyses
def generate_ceo_briefing(opportunities=None, risks=None, recommendations=None):
    # Build a summary from already-computed findings
    prior = ""
    if opportunities and risks and recommendations:
        opp_lines = "\n".join(
            f"  - {o.get('title','')}: {o.get('description','')[:100]}"
            for o in opportunities.get("items", [])
        )
        risk_lines = "\n".join(
            f"  - {r.get('title','')} [{r.get('severity','')}]: {r.get('evidence','')[:100]}"
            for r in risks.get("items", [])
        )
        rec_lines = "\n".join(
            f"  - [{r.get('priority','')}] {r.get('recommendation','')[:100]}"
            for r in recommendations.get("items", [])
        )
        prior = f"""
The intelligence system has already identified:

OPPORTUNITIES:
{opp_lines}

RISKS:
{risk_lines}

RECOMMENDATIONS:
{rec_lines}

Your briefing must reference these specific findings.
"""

    # Also retrieve fresh chunks for additional context
    query = "BMW strategic situation executive summary key developments"
    chunks = retrieve(query, top_k=10, rerank_top=5)
    context = format_context(chunks)

    prompt = f"""{prior}
Based on the findings above and the additional context below,
write an executive CEO briefing.

ADDITIONAL CONTEXT:
{context}

Structure your response exactly as:

1. WHAT HAPPENED
(2-3 sentences on the most significant recent developments)

2. WHY IT MATTERS
(2-3 sentences on strategic implications —
reference the specific opportunities and risks above)

3. WHAT TO DO NEXT
(Reference the specific recommendations above,
explain which to prioritize and why)

4. CONFIDENCE LEVEL
(High/Medium/Low with a brief reason)"""

    answer = ask_llm(prompt, "")
    return {
        "type": "ceo_briefing",
        "answer": answer,
        "sources": extract_sources(chunks)
    }

# Live custom query - used by dashboard's Ask Intelligence
def custom_query(question):
    chunks = retrieve(question, top_k=12, rerank_top=6)
    context = format_context(chunks)
    answer = ask_llm(question, context, temperature=0.2)  # lower = more faithful to evidence
    return {"answer": answer, "sources": chunks}    


# Run every analysis module once (used for testing this file directly)
def run_full_analysis():
    tasks = [
        ("opportunities", analyze_opportunities),
        ("risks", analyze_risks),
        ("trends", analyze_trends),
        ("competitors", analyze_competitors),
        ("recommendations", generate_recommendations),
        ("ceo_briefing", generate_ceo_briefing),
    ]

    results = {}
    for key, func in tasks:
        print(f"Analyzing: {key}")
        results[key] = func()
    return results


if __name__ == "__main__":
    run_full_analysis()
    print("All analysis modules ran successfully")