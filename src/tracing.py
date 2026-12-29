"""
Records what the agent does: every step, how long it took and how many tokens it used.

Each run is written to traces/<time>.jsonl. With OTEL_EXPORTER_OTLP_ENDPOINT set, the
same steps also go to any tool that reads OpenTelemetry, such as Langfuse or Jaeger.

    python -m src.tracing                 show the newest run
    python -m src.tracing traces/x.jsonl  show one run
"""
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult)

FOLDER = Path(os.getenv("TRACE_DIR", "traces"))


class FileExporter(SpanExporter):
    """One line per finished step. Steps can finish at the same time, so they take turns to write."""
    turn = threading.Lock()

    def export(self, spans):
        with self.turn:
            return self._write(spans)

    def _write(self, spans):
        FOLDER.mkdir(parents=True, exist_ok=True)
        for s in spans:
            first = datetime.fromtimestamp(s.start_time / 1e9)
            name = f"{s.context.trace_id:032x}"
            old = next(FOLDER.glob(f"*_{name[:8]}.jsonl"), None)
            path = old or FOLDER / f"{first:%Y-%m-%d_%H-%M-%S}_{name[:8]}.jsonl"
            line = {"step": s.name, "id": f"{s.context.span_id:016x}",
                    "parent": f"{s.parent.span_id:016x}" if s.parent else None,
                    "start": s.start_time, "seconds": round((s.end_time - s.start_time) / 1e9, 3),
                    "ok": s.status.is_ok or s.status.is_unset, **{"info": dict(s.attributes or {})}}
            with path.open("a") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS


_provider = TracerProvider(resource=Resource.create({"service.name": "bmw-strategic-agent"}))
_provider.add_span_processor(SimpleSpanProcessor(FileExporter()))
if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
_tracer = _provider.get_tracer("agent")


@contextmanager
def step(name, **info):
    """Time a step. Steps started inside it become its children."""
    with _tracer.start_as_current_span(name) as span:
        note(**info)
        yield span


def note(**info):
    """Add facts to the running step."""
    span = trace.get_current_span()
    for key, value in info.items():
        if value is not None:
            span.set_attribute(key, value if isinstance(value, (str, int, float, bool)) else str(value))


def traced_chat(name, model, messages, options=None):
    """ollama.chat, with time and tokens recorded."""
    import ollama
    with step(name) as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", "ollama")
        span.set_attribute("gen_ai.request.model", model)
        answer = ollama.chat(model=model, messages=messages, options=options or {})
        for key, field in (("input", "prompt_eval_count"), ("output", "eval_count")):
            if answer.get(field) is not None:
                span.set_attribute(f"gen_ai.usage.{key}_tokens", answer[field])
        return answer


def read(path):
    return sorted((json.loads(x) for x in Path(path).read_text().splitlines()), key=lambda s: s["start"])


def show(path):
    """The steps as a tree, then the share of each kind of step."""
    steps = read(path)
    lines, kinds = [], {}
    children = {}
    for s in steps:
        children.setdefault(s["parent"], []).append(s)

    def walk(parent, depth):
        for s in children.get(parent, []):
            info = s["info"]
            tokens = [info.get(f"gen_ai.usage.{k}_tokens") for k in ("input", "output")]
            facts = [f"{tokens[0]} tokens in, {tokens[1]} out"] if tokens[0] is not None else []
            facts += [f"{k}: {v}" for k, v in info.items() if not k.startswith("gen_ai")]
            state = "" if s["ok"] else "  FAILED"
            lines.append(f"{s['seconds']:8.2f} s  {'  ' * depth}{s['step']}{state}  {'; '.join(facts)[:110]}")
            if s["id"] not in children:
                k = kinds.setdefault(s["step"], [0, 0.0])
                k[0] += 1
                k[1] += s["seconds"]
            walk(s["id"], depth + 1)

    walk(None, 0)
    total = sum(v[1] for v in kinds.values()) or 1
    lines.append("")
    for name, (n, sec) in sorted(kinds.items(), key=lambda x: -x[1][1]):
        lines.append(f"{sec / total:5.0%}  {name}, {n} times, {sec:.1f} s")
    return "\n".join(lines)


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(map(str, FOLDER.glob("*.jsonl")))[-1:]
    print(show(files[0]) if files else "No recorded run yet.")
