"""
Measure how well each search method finds the right articles.

    python evaluation/evaluate.py            all methods (downloads the two models)
    python evaluation/evaluate.py --keyword  keyword search only, no model needed

On GitHub the methods run on several machines at once (--part), then --join puts them together.

The questions and their expected articles are in questions.json. They were fixed
before the first run. The "tune" questions are for choosing settings, the "test"
questions only for the final numbers.
"""
import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ranking import KeywordIndex, clean_words, fuse, plain_words  # noqa: E402

KEEP = 5          # the agent's language model sees only the first few results
CANDIDATES = 10   # what the search passed to the reranker before this evaluation
MORE = 30


def articles(chunks):
    """Two parts of one article count once."""
    return list(dict.fromkeys(c["article_id"] for c in chunks))


def score(found, wanted, k=KEEP):
    hits = [a in wanted for a in found[:k]]
    first = hits.index(True) + 1 if any(hits) else None
    gain = sum(1 / math.log2(i + 2) for i, h in enumerate(hits) if h)
    best = sum(1 / math.log2(i + 2) for i in range(min(k, len(wanted))))
    return {"hit": float(any(hits)), "first": float(bool(hits and hits[0])),
            "mrr": 1 / first if first else 0.0, "ndcg": gain / best}


def interval(values, rounds=5000, seed=1):
    """95 % range of the mean when the questions are drawn again and again."""
    rnd = random.Random(seed)
    means = sorted(statistics.fmean(rnd.choices(values, k=len(values))) for _ in range(rounds))
    return [round(means[int(rounds * 0.025)], 3), round(means[int(rounds * 0.975)], 3)]


class Models:
    """The same two models as src/retrieve.py, with the vectors kept in memory."""

    def __init__(self, chunks):
        import numpy as np
        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.np, self.chunks = np, chunks
        self.embedder = SentenceTransformer("BAAI/bge-m3")
        self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
        self.vectors = self.embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)

    def search(self, query, top_k):
        close = self.vectors @ self.embedder.encode(query, normalize_embeddings=True)
        return [self.chunks[i] for i in self.np.argsort(-close)[:top_k]]

    def rerank(self, query, chunks):
        points = self.reranker.predict([(query, c["text"]) for c in chunks])
        order = sorted(range(len(chunks)), key=lambda i: -points[i])
        return [chunks[i] for i in order], float(max(points))


def build(chunks, keyword_only):
    old, new = KeywordIndex(chunks, plain_words), KeywordIndex(chunks, clean_words)
    methods = {
        "keyword, split at spaces": lambda q: (old.search(q, CANDIDATES), None),
        "keyword, cleaned words": lambda q: (new.search(q, CANDIDATES), None),
    }
    if keyword_only:
        return methods
    m = Models(chunks)

    def hybrid(index, n):
        return lambda q: fuse(index.search(q, n), m.search(q, n))[:n]

    def reranked(index, n):
        both = hybrid(index, n)
        return lambda q: m.rerank(q, both(q))

    methods["meaning (bge-m3)"] = lambda q: (m.search(q, CANDIDATES), None)
    methods["both, no reranker"] = lambda q: (hybrid(new, CANDIDATES)(q), None)
    methods["both + reranker, 10 candidates, split at spaces"] = reranked(old, CANDIDATES)
    methods["both + reranker, 10 candidates"] = reranked(new, CANDIDATES)
    methods["both + reranker, 30 candidates"] = reranked(new, MORE)
    return methods


def run(questions, methods):
    rows = []
    for name, search in methods.items():
        search("warm up")
        for q in questions:
            start = time.perf_counter()
            found, top = search(q["question"])
            ms = (time.perf_counter() - start) * 1000
            row = {"method": name, "id": q["id"], "split": q["split"], "kind": q["kind"],
                   "ms": round(ms, 2), "top_score": top, "found": articles(found)[:KEEP]}
            if q["answers"]:
                row.update(score(articles(found), {a["article_id"] for a in q["answers"]}))
            rows.append(row)
    return rows


PARTS = {  # the reranker is slow, so each of its methods gets its own machine
    "light": ["keyword, split at spaces", "keyword, cleaned words", "meaning (bge-m3)", "both, no reranker"],
    "old": ["both + reranker, 10 candidates, split at spaces"],
    "new": ["both + reranker, 10 candidates"],
    "more": ["both + reranker, 30 candidates"],
}


def summary(rows, split):
    out = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == name and r["split"] == split]
        asked = [r for r in mine if "hit" in r]
        times = sorted(r["ms"] for r in mine)
        out[name] = {
            "questions": len(asked),
            **{m: round(statistics.fmean(r[m] for r in asked), 3) for m in ("hit", "first", "mrr", "ndcg")},
            "mrr_range": interval([r["mrr"] for r in asked]),
            "hit_by_kind": {k: round(statistics.fmean(r["hit"] for r in asked if r["kind"] == k), 3)
                            for k in ("same words", "other words")},
            "ms_median": round(statistics.median(times), 1),
            "ms_p95": round(times[math.ceil(len(times) * 0.95) - 1], 1),
        }
    return out


def compare(rows, a, b, split="test"):
    """Difference b - a on the same questions, so easy and hard questions cancel out."""
    def of(name):
        return {r["id"]: r for r in rows if r["method"] == name and r["split"] == split and "hit" in r}
    x, y = of(a), of(b)
    diff = [y[i]["mrr"] - x[i]["mrr"] for i in x]
    return {"from": a, "to": b, "mrr": round(statistics.fmean(diff), 3), "range": interval(diff)}


def no_answer(rows, method):
    """Choose a minimum score on the tune questions, then check it on the test questions."""
    mine = [r for r in rows if r["method"] == method]

    def rates(split, limit):
        good = [r["top_score"] >= limit for r in mine if r["split"] == split and "hit" in r]
        bad = [r["top_score"] < limit for r in mine if r["split"] == split and "hit" not in r]
        return statistics.fmean(good), statistics.fmean(bad), len(good), len(bad)

    limits = sorted({r["top_score"] for r in mine if r["split"] == "tune"})
    limit = max(limits, key=lambda t: sum(rates("tune", t)[:2]))
    kept, refused, n, m = rates("test", limit)
    return {"method": method, "limit": round(limit, 4), "answerable_kept": round(kept, 3),
            "unanswerable_refused": round(refused, 3), "answerable": n, "unanswerable": m}


def choose(tune, close=0.01):
    """The fastest method among those that are as good as the best one on the tune questions."""
    best = max(s["mrr"] for s in tune.values())
    return min((n for n in tune if tune[n]["mrr"] >= best - close), key=lambda n: tune[n]["ms_median"])


def table(result):
    lines = ["| Search | Right article in the first 5 | On place 1 | MRR (95 % range) | nDCG@5 | Median time |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, s in result["test"].items():
        hit, first = (round(s[m] * s["questions"]) / s["questions"] for m in ("hit", "first"))
        lines.append(f"| {name} | {hit:.0%} | {first:.0%} | {s['mrr']:.2f} "
                     f"({s['mrr_range'][0]:.2f}–{s['mrr_range'][1]:.2f}) | {s['ndcg']:.2f} | {s['ms_median']:.0f} ms |")
    return "\n".join(lines)


def finish(rows, chunks, out):
    result = {"chunks": len(chunks), "tune": summary(rows, "tune"), "test": summary(rows, "test")}
    before = "both + reranker, 10 candidates, split at spaces"
    if len(result["test"]) == sum(map(len, PARTS.values())):  # every method was measured
        chosen = choose(result["tune"])
        result["chosen_on_tune"] = chosen
        result["comparisons"] = [compare(rows, a, b) for a, b in (
            ("keyword, split at spaces", chosen), ("both, no reranker", before), (before, chosen),
            (chosen, "both + reranker, 30 candidates"))]
        result["no_answer"] = no_answer(rows, before)       # needs the score of the reranker
    result["rows"] = rows
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(table(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keyword", action="store_true")
    p.add_argument("--part", choices=PARTS)
    p.add_argument("--join", nargs="+", metavar="FILE")
    p.add_argument("--out", default=str(ROOT / "results" / "retrieval.json"))
    args = p.parse_args()

    chunks = json.loads((ROOT / "data" / "chunks.json").read_text())
    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text())
    if args.join:
        order = [m for names in PARTS.values() for m in names]
        rows = [r for f in args.join for r in json.loads(Path(f).read_text())["rows"]]
        rows.sort(key=lambda r: (order.index(r["method"]), r["id"]))
    else:
        methods = build(chunks, args.keyword)
        if args.part:
            methods = {n: methods[n] for n in PARTS[args.part]}
        rows = run(questions, methods)
    finish(rows, chunks, args.out)


if __name__ == "__main__":
    main()
