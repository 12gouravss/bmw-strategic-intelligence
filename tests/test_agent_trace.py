"""Runs the whole agent with a stand-in for the language model and the search."""
import json
import sys
import types

import pytest

ANSWERS = {
    "planning how": {"plan": "look at China", "searches": ["BMW China", "BMW margin"]},
    "strategic RISKS": {"risks": [{"title": "China", "severity": "High", "evidence": "sales fell"}]},
    "strategic OPPORTUNITIES": {"opportunities": []},
    "market TRENDS": {"trends": []},
    "recommend strategic actions": {"recommendations": [{"action": "a", "rationale": "b"}]},
    "validation auditor": {"verdict": "SUPPORTED", "confidence": 80, "reasoning": "r"},
    "ONE specific search": {"confidence": 50, "gaps": "margin", "next_search": "BMW margin 2026"},
    "devil's advocate": {"counterargument": "c", "robustness": "MODERATE"},
}


@pytest.fixture
def agent(monkeypatch, tmp_path):
    def chat(model, messages, options):
        prompt = messages[-1]["content"]
        reply = next(v for k, v in ANSWERS.items() if k.lower() in prompt.lower())
        return {"message": {"content": json.dumps(reply)}, "prompt_eval_count": 100, "eval_count": 20}

    chunk = {"id": "1", "title": "BMW cuts forecast", "text": "x", "source": "s", "url": "u"}
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(chat=chat))
    from src import agent_core, tracing
    from src.tools import search_tool
    monkeypatch.setattr(search_tool, "retrieve", lambda *a, **k: [chunk])
    monkeypatch.setattr(search_tool, "format_context", lambda c: "evidence")
    monkeypatch.setattr(tracing, "FOLDER", tmp_path)
    return agent_core, tracing, tmp_path


def test_every_step_of_a_run_is_recorded(agent):
    agent_core, tracing, folder = agent
    result = agent_core.run_reflexive_agent("What about China?", verbose=False)
    assert len(result["rounds"]) == 2          # confidence stayed at 50, so it searched again

    files = list(folder.glob("*.jsonl"))
    assert len(files) == 1
    steps = tracing.read(files[0])
    names = [s["step"] for s in steps]
    assert names[0] == "agent run"
    assert names.count("research round") == 2
    assert names.count("search") == 3          # two planned searches and one to fill the gap
    assert names.count("judge own confidence") == 2
    assert names.count("argue against it") == 1

    root = steps[0]
    assert root["parent"] is None and root["info"]["rounds"] == 2
    rounds = {s["id"] for s in steps if s["step"] == "research round"}
    assert all(s["parent"] in rounds for s in steps if s["step"] == "search")
    judged = next(s for s in steps if s["step"] == "judge own confidence")
    assert judged["info"]["gen_ai.usage.input_tokens"] == 100

    text = tracing.show(files[0])
    assert "100 tokens in, 20 out" in text and "find risks, 2 times" in text


def test_a_failed_step_is_marked(agent):
    _, tracing, folder = agent
    with pytest.raises(ValueError):
        with tracing.step("search"):
            raise ValueError("no database")
    assert "FAILED" in tracing.show(next(folder.glob("*.jsonl")))


def test_steps_reach_an_opentelemetry_receiver(tmp_path):
    """Langfuse and Jaeger take the same request."""
    import os
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    code = "from src import tracing\nwith tracing.step('agent run'): pass\ntracing._provider.force_flush()"
    env = {**os.environ, "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
           "NO_PROXY": "127.0.0.1", "TRACE_DIR": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=30)
    server.shutdown()
    assert seen and seen[0][0] == "/v1/traces" and b"agent run" in seen[0][1]
