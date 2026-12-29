"""The team of agents with a stand-in for the language model and the search."""
import json
import sys
import threading
import types

import pytest

from tests.test_agent_trace import ANSWERS

GOOD = {"action": "Lower prices in China", "rationale": "sales fell there"}


@pytest.fixture
def team(monkeypatch, tmp_path):
    """Returns a function that runs the team; `change` replaces some of the model's answers."""
    def run(change=None):
        answers, asked, lock = {**(change or {}), **{k: v for k, v in ANSWERS.items() if k not in (change or {})}}, [], threading.Lock()

        def chat(model, messages, options):
            prompt = messages[-1]["content"]
            with lock:
                asked.append(prompt)
            reply = next(v for k, v in answers.items() if k.lower() in prompt.lower())
            reply = reply(prompt) if callable(reply) else reply
            return {"message": {"content": reply if isinstance(reply, str) else json.dumps(reply)}}

        monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(chat=chat))
        from src import agent_team, tracing
        monkeypatch.setattr(tracing, "FOLDER", tmp_path)
        monkeypatch.setattr(agent_team, "search_tool", lambda q: {
            "context": f"evidence about {q}", "chunks": [{"title": q}], "num_results": 1})
        return agent_team.run_team("What about China?"), asked
    return run


def test_the_team_gives_the_same_kind_of_result_as_the_single_agent(team):
    result, _ = team()
    assert [len(r["searches"]) for r in result["rounds"]] == [2, 1]          # one more search to fill the gap
    assert result["rounds"][0]["analysis"]["risks"][0]["title"] == "China"
    rec = result["final_recommendations"][0]
    assert rec["verdict"] == "SUPPORTED" and rec["counterargument"] == "c" and not rec["rewritten"]
    assert result["overall_confidence"] == 80


def test_analysts_read_the_new_evidence_and_the_judge_reads_all(team):
    _, asked = team()
    risks = [p for p in asked if "strategic RISKS" in p]
    assert len(risks) == 2 and "margin 2026" in risks[1] and "BMW China" not in risks[1]
    judged = [p for p in asked if "ONE specific search" in p]
    assert "BMW China" in judged[1] and "margin 2026" in judged[1]


def test_analysts_work_at_the_same_time(team):
    together = threading.Barrier(3, timeout=10)      # breaks unless all three are there at once

    def wait(answer):
        return lambda prompt: together.wait() is not None and answer

    result, _ = team({"strategic RISKS": wait({"risks": []}), "strategic OPPORTUNITIES": wait({"opportunities": []}),
                      "market TRENDS": wait({"trends": []})})
    assert len(result["rounds"]) == 2


def test_a_rejected_recommendation_is_written_again_once(team):
    def audit(prompt):
        good = "Lower prices" in prompt
        return {"verdict": "SUPPORTED" if good else "UNSUPPORTED", "confidence": 90 if good else 20, "reasoning": "no source"}

    result, asked = team({"validation auditor": audit, "An auditor rejected": GOOD})
    rec, = result["final_recommendations"]
    assert rec["action"] == GOOD["action"] and rec["rewritten"] and rec["verdict"] == "SUPPORTED"
    assert "no source" in next(p for p in asked if "An auditor rejected" in p)


@pytest.mark.parametrize("answer", [GOOD, "no JSON at all", {"action": "x"}])
def test_it_stops_and_stays_marked_if_the_second_try_is_no_better(team, answer):
    result, asked = team({"validation auditor": {"verdict": "UNSUPPORTED", "confidence": 20, "reasoning": "r"},
                          "An auditor rejected": answer})
    rec, = result["final_recommendations"]
    assert rec["verdict"] == "UNSUPPORTED" and rec["action"] == "a"
    assert sum("An auditor rejected" in p for p in asked) == 1


def test_steps_of_parallel_members_are_in_one_record(team, tmp_path):
    team()
    from src import tracing
    path, = tmp_path.glob("*.jsonl")
    steps = tracing.read(path)
    root = next(s for s in steps if s["parent"] is None)
    assert root["step"] == "agent run"
    assert sum(s["step"] == "search" for s in steps) == 3
    assert {s["parent"] for s in steps if s is not root} == {root["id"]}
