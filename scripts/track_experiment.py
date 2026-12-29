import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import mlflow

from api import retriever

QUERIES = [
    "BMW EV strategy in China",
    "solid state battery investment",
    "competition from Chinese automakers",
    "luxury EV market in India",
    "autonomous driving technology",
]


def main(top_k=5):
    mlflow.set_experiment("bmw-retrieval")
    with mlflow.start_run():
        chunks = retriever._index().chunks
        mlflow.log_param("retriever", "bm25")
        mlflow.log_param("top_k", top_k)
        mlflow.log_param("n_chunks", len(chunks))

        latencies, hit_counts, covered = [], [], 0
        for q in QUERIES:
            t = time.perf_counter()
            hits = retriever.search(q, top_k=top_k)
            latencies.append((time.perf_counter() - t) * 1000)
            hit_counts.append(len(hits))
            covered += 1 if hits else 0

        mlflow.log_metric("queries", len(QUERIES))
        mlflow.log_metric("coverage", covered / len(QUERIES))
        mlflow.log_metric("avg_hits", statistics.mean(hit_counts))
        mlflow.log_metric("avg_latency_ms", statistics.mean(latencies))
        print(f"Logged a run to ./mlruns  (coverage={covered}/{len(QUERIES)}, "
              f"avg_latency={statistics.mean(latencies):.1f} ms)")


if __name__ == "__main__":
    main()
