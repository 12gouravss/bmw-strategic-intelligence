"""
The single agent and the team on the same question: time, model calls, tokens and verdicts.

    python evaluation/compare_agents.py --who team --question 0 --out part/team-0.json
    python evaluation/compare_agents.py --join part/*.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(".")
QUESTIONS = [
    "What should BMW do about the China market decline?",
    "How should BMW respond to the new electric cars of its competitors?",
    "Should BMW keep investing in hydrogen?",
]


def run(who, number):
    from src import tracing
    from src.agent_core import MODEL, run_reflexive_agent
    from src.agent_team import AT_ONCE, run_team
    from src.retrieve import retrieve
    retrieve("warm up", rerank_top=1)                 # so that loading the models is not part of the time
    tracing.traced_chat("warm up", MODEL, [{"role": "user", "content": "Say yes."}])
    before = set(tracing.FOLDER.glob("*.jsonl"))
    start = time.time()
    result = run_team(QUESTIONS[number]) if who == "team" else run_reflexive_agent(QUESTIONS[number], verbose=False)
    seconds = time.time() - start
    path, = set(tracing.FOLDER.glob("*.jsonl")) - before
    calls = [s for s in tracing.read(path) if "gen_ai.request.model" in s["info"]]
    recs = result["final_recommendations"]
    return {"who": who, "question": QUESTIONS[number], "model": MODEL, "at_once": AT_ONCE if who == "team" else 1,
            "seconds": round(seconds), "rounds": len(result["rounds"]), "model_calls": len(calls),
            "model_seconds": round(sum(s["seconds"] for s in calls)),
            "tokens_out": sum(s["info"].get("gen_ai.usage.output_tokens", 0) for s in calls),
            "verdicts": [r["verdict"] for r in recs], "rewritten": sum(r.get("rewritten", False) for r in recs),
            "recommendations": [r["action"] for r in recs]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--who", choices=("single", "team"))
    p.add_argument("--question", type=int, default=0)
    p.add_argument("--out", default="results/agents.json")
    p.add_argument("--join", nargs="+")
    args = p.parse_args()
    if args.join:
        answer = sorted((json.loads(Path(f).read_text()) for f in args.join), key=lambda r: (QUESTIONS.index(r["question"]), r["who"]))
    else:
        answer = run(args.who, args.question)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(answer, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(answer, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
