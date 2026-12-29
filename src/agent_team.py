"""
The agent as a team, built with LangGraph.

Each member has one job, and members that don't need each other work at the same time:

    planner -> researcher (one per search) -> risks, opportunities, trends -> judge
       judge  -> researcher again, if something important is missing
       judge  -> writer -> checker (one per recommendation)
       checkers -> writer again, once, for every recommendation the evidence does not support
       checkers -> finish

    python -m src.agent_team "What should BMW do about China?"
"""
import json
import operator
import os
import sys
from typing import Annotated, TypedDict

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from src import agent_core as core
from src.tools.analysis_tools import analyze_opportunities_tool, analyze_risks_tool, analyze_trends_tool
from src.tools.search_tool import search_tool
from src.tools.validation_tool import assess_confidence_tool, contrarian_tool, validate_recommendation_tool
from src.tracing import note, step, traced_chat

AT_ONCE = int(os.getenv("AGENTS_AT_ONCE", "4"))
RANK = {"SUPPORTED": 2, "PARTIALLY_SUPPORTED": 1, "UNSUPPORTED": 0}


class Team(TypedDict, total=False):
    goal: str
    plan: dict
    searches: list
    round: int
    evidence: Annotated[list, operator.add]     # one entry per search
    findings: Annotated[list, operator.add]     # one entry per analyst and round
    rounds: Annotated[list, operator.add]
    drafts: list                                # what the writer wrote last
    rewritten: bool
    checks: Annotated[list, operator.add]       # one entry per checked draft


class Recommendation(BaseModel):
    action: str = Field(min_length=5, description="one specific action for BMW")
    rationale: str = Field(min_length=5, description="why, using only facts from the evidence")


# ------------------------------------------------------------- helpers
def _text(evidence, round_=None):
    return "".join(f"\n\n--- Evidence for '{e['query']}' ---\n{e['context']}"
                   for e in evidence if round_ in (None, e["round"]))


def _ask(prompt):
    """Any LangChain prompt goes through the same recorded model call as the rest of the agent."""
    role = {"human": "user", "system": "system"}
    answer = traced_chat("rewrite a recommendation", model=core.MODEL, options={"temperature": 0.2},
                         messages=[{"role": role[m.type], "content": m.content} for m in prompt.to_messages()])
    return answer["message"]["content"]


_shape = PydanticOutputParser(pydantic_object=Recommendation)
_rewrite = ChatPromptTemplate.from_messages([
    ("system", "You are a strategic advisor. You only recommend what the evidence supports. {shape}"),
    ("human", "GOAL: {goal}\n\nAn auditor rejected this recommendation.\nRECOMMENDATION: {draft}\n"
              "REASON: {reason}\n\nEVIDENCE:\n{evidence}\n\nWrite one better recommendation that the evidence supports."),
]).partial(shape=_shape.get_format_instructions()) | RunnableLambda(_ask) | _shape


# ------------------------------------------------------------- members
def planner(team):
    plan = core.make_plan(team["goal"])
    return {"plan": plan, "searches": plan.get("searches") or [team["goal"]], "round": 1}


def researcher(job):
    with step("search", query=job["query"]):
        found = search_tool(job["query"])
        note(results=found["num_results"], first=(found["chunks"] or [{}])[0].get("title"))
    return {"evidence": [{**job, "context": found["context"], "chunks": found["chunks"], "num_results": found["num_results"]}]}


def analyst(kind, tool):
    def work(team):
        result = tool(_text(team["evidence"], team["round"]))["result"]
        return {"findings": [{"round": team["round"], "kind": kind, "items": result.get(kind, [])}]}
    return work


def judge(team):
    said = assess_confidence_tool(team["goal"], _text(team["evidence"]))["result"]
    now = team["round"]
    confidence, enough = said.get("confidence", 60), said.get("sufficient", True)
    record = {
        "round": now,
        "searches": [{"query": e["query"], "num_results": e["num_results"]} for e in team["evidence"] if e["round"] == now],
        "analysis": {f["kind"]: f["items"] for f in team["findings"] if f["round"] == now},
        "confidence": confidence, "sufficient": enough, "gaps": said.get("gaps", "none"),
    }
    wanted = said.get("next_search")
    missing = not (confidence >= core.CONFIDENCE_THRESHOLD and enough)
    if missing and now < core.MAX_RESEARCH_ROUNDS and wanted and wanted != "none":
        return {"rounds": [record], "searches": [wanted], "round": now + 1}
    return {"rounds": [record], "searches": []}


def writer(team):
    if not team.get("checks"):
        found = {kind: [i for f in team["findings"] if f["kind"] == kind for i in f["items"]]
                 for kind in ("risks", "opportunities", "trends")}
        drafts = core.make_recommendations(team["goal"], found, _text(team["evidence"]))
        return {"drafts": [{"slot": i, "action": d.get("action", ""), "rationale": d.get("rationale", "")}
                           for i, d in enumerate(drafts)]}
    drafts = []
    for c in _rejected(team):
        try:
            new = _rewrite.invoke({"goal": team["goal"], "draft": f"{c['action']} ({c['rationale']})",
                                   "reason": c["validation_reasoning"], "evidence": _text(team["evidence"])})
        except ValueError:                       # no usable answer: the first one stays, marked as unsupported
            continue
        drafts.append({"slot": c["slot"], **new.model_dump()})
    return {"drafts": drafts, "rewritten": True}


def checker(job):
    text = f"{job['action']} — {job['rationale']}"
    said = validate_recommendation_tool(text, job["evidence"])["result"]
    against = contrarian_tool(text, job["evidence"])["result"]
    return {"checks": [{
        "slot": job["slot"], "action": job["action"], "rationale": job["rationale"], "rewritten": job["rewritten"],
        "verdict": said.get("verdict", "UNKNOWN"), "confidence": said.get("confidence", 50),
        "validation_reasoning": said.get("reasoning", ""),
        "counterargument": against.get("counterargument", "N/A"), "key_risk": against.get("key_risk", "N/A"),
        "blind_spot": against.get("blind_spot", ""), "robustness": against.get("robustness", "MODERATE"),
    }]}


# --------------------------------------------------------------- rules
def _rejected(team):
    return [c for c in team["checks"] if c["verdict"] == "UNSUPPORTED"]


def to_research(team):
    return [Send("researcher", {"query": q, "round": team["round"]}) for q in team["searches"]]


def after_judge(team):
    return to_research(team) or "writer"


def after_writer(team):
    evidence, again = _text(team["evidence"]), bool(team.get("rewritten"))
    return [Send("checker", {**d, "evidence": evidence, "rewritten": again}) for d in team["drafts"]] or END


def after_checks(team):
    return "writer" if _rejected(team) and not team.get("rewritten") else END


def build():
    graph = StateGraph(Team)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    analysts = {"risks": analyze_risks_tool, "opportunities": analyze_opportunities_tool, "trends": analyze_trends_tool}
    for kind, tool in analysts.items():
        graph.add_node(f"{kind} analyst", analyst(kind, tool))
        graph.add_edge("researcher", f"{kind} analyst")
    graph.add_node("judge", judge)
    graph.add_node("writer", writer)
    graph.add_node("checker", checker)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", to_research, ["researcher"])
    graph.add_edge([f"{kind} analyst" for kind in analysts], "judge")
    graph.add_conditional_edges("judge", after_judge, ["researcher", "writer"])
    graph.add_conditional_edges("writer", after_writer, ["checker", END])
    graph.add_conditional_edges("checker", after_checks, ["writer", END])
    return graph.compile()


def run_team(goal):
    """Same result as run_reflexive_agent, so the dashboard can show either."""
    with step("agent run", goal=goal):
        team = build().invoke({"goal": goal}, {"max_concurrency": AT_ONCE})
        best = {}
        for c in team.get("checks", []):         # a rewritten one only replaces the first if it is supported better
            if c["slot"] not in best or RANK.get(c["verdict"], 0) > RANK.get(best[c["slot"]]["verdict"], 0):
                best[c["slot"]] = c
        final = [{k: v for k, v in best[i].items() if k != "slot"} for i in sorted(best)]
        confidence = round(sum(r["confidence"] for r in final) / len(final)) if final else 0
        note(rounds=len(team["rounds"]), confidence=confidence, rewritten=sum(r["rewritten"] for r in final))
        return {"goal": goal, "plan": team["plan"], "rounds": team["rounds"],
                "final_recommendations": final, "overall_confidence": confidence}


if __name__ == "__main__":
    print(json.dumps(run_team(" ".join(sys.argv[1:]) or "What should BMW do about the China market decline?"), indent=2, ensure_ascii=False))
