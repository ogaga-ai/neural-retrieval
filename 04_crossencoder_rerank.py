"""
04_crossencoder_rerank.py

Stage 3: Cross-encoder re-ranking of bi-encoder top-100 candidates.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Fine-tuned on MS MARCO with pointwise binary relevance labels
- Jointly encodes [query, passage] as a single sequence through BERT
- Outputs a single relevance score (not an embedding)
- Much more accurate than bi-encoder but ~10-50x slower

This is the precision stage -- applied only to top-100 candidates
to keep overall latency acceptable.

Architecture comparison:
  Bi-encoder:    query -> encoder -> q_emb
                 doc   -> encoder -> d_emb     score = q_emb . d_emb
                 (independent encoding, can pre-compute doc embeddings)

  Cross-encoder: [query, doc] -> encoder -> relevance_score
                 (joint encoding, cannot pre-compute, but far more accurate)
"""

import os
import json
import time

import numpy as np
import pandas as pd
from sentence_transformers.cross_encoder import CrossEncoder

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

BIENC_RESULTS_PATH = os.path.join(RESULTS_DIR, "biencoder_top100.json")
CROSSENC_RESULTS_PATH = os.path.join(RESULTS_DIR, "crossencoder_top10.json")

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_OUT = 10


def main():
    print("Loading data...")
    corpus_df = pd.read_csv(os.path.join(DATA_DIR, "corpus.csv"))
    queries_df = pd.read_csv(os.path.join(DATA_DIR, "queries.csv"))
    with open(os.path.join(DATA_DIR, "qrels.json")) as f:
        qrels = json.load(f)
    with open(BIENC_RESULTS_PATH) as f:
        bienc_results = json.load(f)

    corpus_map = dict(zip(corpus_df["passage_id"], corpus_df["text"]))

    print(f"Loading cross-encoder: {MODEL_NAME}")
    model = CrossEncoder(MODEL_NAME, max_length=512)

    print("\nRunning cross-encoder re-ranking (bi-encoder top-100 -> top-10)...")
    results = {}
    latencies = []

    queries_list = queries_df.to_dict("records")
    for i, row in enumerate(queries_list):
        qid = str(row["query_id"])
        query = row["query"]

        candidates = bienc_results.get(qid, [])
        if not candidates:
            results[qid] = []
            continue

        t0 = time.time()

        pids = [pid for pid, _ in candidates]
        texts = [corpus_map[pid] for pid in pids]

        # Cross-encoder scores each (query, passage) pair jointly
        pairs = [[query, t] for t in texts]
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)

        top_idx = np.argsort(scores)[::-1][:TOP_K_OUT]
        ranked = [(pids[j], float(scores[j])) for j in top_idx]

        latency_ms = (time.time() - t0) * 1000
        results[qid] = ranked
        latencies.append(latency_ms)

        if (i + 1) % 50 == 0:
            print(
                f"  {i+1}/{len(queries_list)} queries done  "
                f"(avg latency {np.mean(latencies):.1f} ms)"
            )

    with open(CROSSENC_RESULTS_PATH, "w") as f:
        json.dump(results, f)
    print(f"\nSaved cross-encoder results to {CROSSENC_RESULTS_PATH}")

    mrr = evaluate_mrr(results, qrels, k=10)
    avg_lat = np.mean(latencies)
    print(f"\n--- Cross-Encoder Stage 3 Results ---")
    print(f"  MRR@10       : {mrr:.4f}")
    print(f"  Avg latency  : {avg_lat:.2f} ms/query")

    metrics_path = os.path.join(RESULTS_DIR, "stage_metrics.json")
    with open(metrics_path) as f:
        metrics = json.load(f)
    metrics["crossencoder"] = {
        "mrr10": round(mrr, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "candidates": TOP_K_OUT,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def evaluate_mrr(results, qrels, k=10):
    mrr_scores = []
    for qid, ranked in results.items():
        relevant = set(qrels.get(qid, []))
        if not relevant:
            continue
        mrr = 0.0
        for rank, (pid, _) in enumerate(ranked[:k], 1):
            if pid in relevant:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)
    return np.mean(mrr_scores)


if __name__ == "__main__":
    main()
