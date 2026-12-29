"""
Analysis Tools — specialized analyzers the agent can call.
Each takes evidence context and produces structured analysis of
risks, opportunities, or trends. These are tools BEYOND simple LLM calls.
"""
import os
import sys
sys.path.append(".")

import json
import re

from src.tracing import traced_chat

MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")


def _ask_json(prompt, context, step="analyse"):
    """Helper: ask the LLM and parse JSON, with graceful fallback."""
    full = f"{context}\n\n{prompt}"
    response = traced_chat(step, 
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a precise strategic analyst. Respond with valid JSON only, no markdown fences, no preamble."},
            {"role": "user", "content": full}
        ],
        options={"temperature": 0.2}
    )
    text = re.sub(r"```json|```", "", response["message"]["content"]).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Tool metadata
RISK_TOOL = {
    "name": "analyze_risks",
    "description": "Analyze the evidence for strategic RISKS. Input: evidence context. Returns: structured risks with severity."
}
OPP_TOOL = {
    "name": "analyze_opportunities",
    "description": "Analyze the evidence for strategic OPPORTUNITIES. Input: evidence context. Returns: structured opportunities with impact."
}
TREND_TOOL = {
    "name": "analyze_trends",
    "description": "Analyze the evidence for market TRENDS. Input: evidence context. Returns: structured trends with relevance."
}


def analyze_risks_tool(context):
    """Analyze evidence specifically for risks."""
    data = _ask_json(
        """From the evidence above, identify the key strategic RISKS.
Return JSON: {"risks": [{"title": "...", "severity": "High/Medium/Low", "evidence": "specific fact"}]}
Identify 2-3 risks grounded in the evidence.""",
        context,
        step="find risks"
    )
    if not data:
        data = {"risks": []}
    return {"tool": "analyze_risks", "result": data}


def analyze_opportunities_tool(context):
    """Analyze evidence specifically for opportunities."""
    data = _ask_json(
        """From the evidence above, identify the key strategic OPPORTUNITIES.
Return JSON: {"opportunities": [{"title": "...", "impact": "High/Medium/Low", "evidence": "specific fact"}]}
Identify 2-3 opportunities grounded in the evidence.""",
        context,
        step="find opportunities"
    )
    if not data:
        data = {"opportunities": []}
    return {"tool": "analyze_opportunities", "result": data}


def analyze_trends_tool(context):
    """Analyze evidence specifically for trends."""
    data = _ask_json(
        """From the evidence above, identify the key market TRENDS.
Return JSON: {"trends": [{"title": "...", "relevance": "High/Medium/Low", "evidence": "specific fact"}]}
Identify 2-3 trends grounded in the evidence.""",
        context,
        step="find trends"
    )
    if not data:
        data = {"trends": []}
    return {"tool": "analyze_trends", "result": data}