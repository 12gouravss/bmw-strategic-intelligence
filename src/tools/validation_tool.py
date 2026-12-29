"""
Validation Tool — the agent's self-checking mechanism.
Cross-checks each recommendation against the gathered evidence and
flags any that are not well-supported. This is the agent validating
its own output before presenting — a key 'reflexive' capability.
"""
import os
import sys
sys.path.append(".")

import json
import re

from src.tracing import traced_chat

MODEL = os.getenv("LLM_MODEL", "qwen2.5:14b")

VALIDATION_TOOL = {
    "name": "validate_recommendation",
    "description": "Check whether a recommendation is supported by the evidence. Returns a verdict and reasoning."
}


def validate_recommendation_tool(recommendation, evidence):
    """
    Validate a single recommendation against the evidence.
    Returns a verdict (SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED),
    a confidence score, and reasoning.
    """
    prompt = f"""You are a strict validation auditor. Your job is to check whether
a strategic recommendation is genuinely supported by the evidence.

RECOMMENDATION TO VALIDATE:
{recommendation}

EVIDENCE AVAILABLE:
{evidence}

Assess honestly. Do not assume — only judge based on what the evidence actually says.

Respond in JSON only:
{{"verdict": "SUPPORTED/PARTIALLY_SUPPORTED/UNSUPPORTED",
  "confidence": 0-100,
  "reasoning": "why you reached this verdict",
  "supporting_evidence": "the specific fact that supports it, or 'none found'"}}"""

    response = traced_chat("check evidence for a recommendation", 
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a rigorous auditor. You respond with valid JSON only. You are skeptical and evidence-driven."},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.1}
    )

    text = re.sub(r"```json|```", "", response["message"]["content"]).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {
            "verdict": "PARTIALLY_SUPPORTED",
            "confidence": 50,
            "reasoning": "Validation parsing failed; manual review advised.",
            "supporting_evidence": "N/A"
        }

    return {"tool": "validate_recommendation", "result": result}


def assess_confidence_tool(goal, findings):
    """
    The agent assesses its OWN confidence in whether it has gathered
    enough evidence to answer the goal well. Drives the re-planning loop.
    """
    # Show more accumulated evidence so confidence reflects the full picture
    findings_excerpt = findings[-6000:] if len(findings) > 6000 else findings

    prompt = f"""You are assessing whether you have gathered ENOUGH evidence
to answer a strategic goal well.

GOAL: {goal}

EVIDENCE GATHERED SO FAR:
{findings_excerpt}

Rate your confidence from 0-100 based on how well the evidence lets you answer the goal:
- 0-40: very little relevant evidence, major gaps
- 41-60: some evidence but important gaps remain
- 61-80: good evidence, can answer well with minor gaps
- 81-100: strong, comprehensive evidence

IMPORTANT: If your confidence is 70 or above, you have sufficient evidence.
Set "sufficient" to true when confidence is 70+, false when below 70.
Be consistent between your confidence score and the sufficient flag.

Respond in JSON only:
{{"confidence": <number 0-100>,
  "sufficient": <true if confidence >= 70, else false>,
  "gaps": "what is still missing, or 'none' if sufficient",
  "next_search": "if insufficient, ONE specific search query to fill the biggest gap, or 'none'"}}"""

    response = traced_chat("judge own confidence", 
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a self-aware research assistant. Your confidence score and sufficient flag must be consistent: sufficient is true only when confidence is 70 or above. Respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.2}
    )

    text = re.sub(r"```json|```", "", response["message"]["content"]).strip()
    try:
        result = json.loads(text)
        # Enforce consistency: sufficient must match the confidence score
        conf = result.get("confidence", 60)
        result["sufficient"] = conf >= 70
    except json.JSONDecodeError:
        result = {"confidence": 60, "sufficient": False, "gaps": "parsing failed", "next_search": "none"}

    return {"tool": "assess_confidence", "result": result}


def contrarian_tool(recommendation, evidence):
    """
    Devil's advocate — the agent argues AGAINST its own recommendation.
    Surfaces risks, blind spots, and counterarguments. A recommendation
    that survives this challenge is far more robust.
    """
    prompt = f"""You are a sharp, skeptical strategy critic. Your job is to argue
AGAINST the following recommendation — find its weaknesses, risks, and blind spots.

RECOMMENDATION:
{recommendation}

EVIDENCE CONTEXT:
{evidence}

Play devil's advocate. What could go wrong? What does this recommendation
overlook? Why might it fail? Be specific and tough, but fair.

Respond in JSON only:
{{"counterargument": "the strongest case against this recommendation",
  "key_risk": "the single biggest risk if BMW follows this",
  "blind_spot": "what the recommendation overlooks",
  "robustness": "Rate STRONG if the recommendation holds up well despite your critique, MODERATE if it has notable weaknesses but remains reasonable, WEAK only if your critique seriously undermines it"}}"""

    response = traced_chat("argue against it", 
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a fair but rigorous strategy critic. You stress-test ideas and rate robustness honestly — not everything is weak. Strong recommendations grounded in solid evidence should be rated STRONG or MODERATE; reserve WEAK for recommendations your critique seriously undermines. Respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.3}
    )

    text = re.sub(r"```json|```", "", response["message"]["content"]).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {
            "counterargument": "Could not generate contrarian analysis.",
            "key_risk": "N/A", "blind_spot": "N/A", "robustness": "MODERATE"
        }

    return {"tool": "contrarian", "result": result}