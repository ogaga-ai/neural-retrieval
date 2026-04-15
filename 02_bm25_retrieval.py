"""
02_bm25_retrieval.py

Stage 1: BM25 retrieval over the full corpus.
For each query, retrieve top-1000 candidate passages.
This is the recall stage -- high recall, lower precision.
The bi-encoder and cross-encoder stages re-rank these candidates.
"""

import os
import json
import pickle
import time

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

BM25_INDEX_PATH = os.path.join(DATA_DIR, "bm25_index.pkl")
BM25_RESULTS_PATH = os.path.join(RESULTS_DIR, "bm25_top1000.json")

TOP_K = 1000  # retrieve top-1000 for re-ranking stages


def tokenize(text):
    return text.lower().split()


def build_or_load_index(corpus_df):
    if os.path.exists(BM25_INDEX_PATH):
        print("Loading cached BM25 index...")
        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        return data["index"], data["pids"]

    print(f"Building BM25 index over {len(corpus_df)} passages...")
    t0 = time.time()
    pids = corpus_df["passage_id"].tolist()
    tokenized = [tokenize(t) for t in corpus_df["text"].tolist()]
    index = BM25Okapi(tokenized)
    print(f"  Built in {time.time()-t0:.1f}s")

    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"index": index, "pids": pids}, f)
    print(f"  Saved to {BM25_INDEX_PATH}")
    return index, pids


def main():
    print("Loading corpus and queries...")
    corpus_df = pd.read_csv(os.path.join(DATA_DIR, "corpus.csv"))
    queries_df = pd.read_csv(os.path.join(DATA_DIR, "queries.csv"))
    with open(os.path.join(DATA_DIR, "qrels.json")) as f:
        qrels = json.load(f)

    print(f"  {len(corpus_df)} passages, {len(queries_df)} queries")

    index, pids = build_or_load_index(corpus_df)

    print(f"\nRunning BM25 retrieval (top-{TOP_K} per query)...")
    results = {}
    latencies = []

    for i, row in queries_df.iterrows():
        qid = str(row["query_id"])
        query = row["query"]

        t0 = time.time()
        tokens = tokenize(query)
        scores = index.get_scores(tokens)
        latency_ms = (time.time() - t0) * 1000

        top_idx = np.argsort(scores)[::-1][:TOP_K]
        ranked = [(pids[j], float(scores[j])) for j in top_idx]
        results[qid] = ranked
        latencies.append(latency_ms)

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(queries_df)} queries done")

    with open(BM25_RESULTS_PATH, "w") as f:
        json.dump(results, f)
    print(f"\nSaved BM25 results to {BM25_RESULTS_PATH}")

    # Evaluate BM25
    mrr, recall = evaluate(results, qrels, k_mrr=10, k_recall=1000)
    avg_lat = np.mean(latencies)
    print(f"\n--- BM25 Stage 1 Results ---")
    print(f"  MRR@10        : {mrr:.4f}")
    print(f"  Recall@1000   : {recall:.4f}")
    print(f"  Avg latency   : {avg_lat:.2f} ms/query")

    # Save metrics for comparison
    metrics_path = os.path.join(RESULTS_DIR, "stage_metrics.json")
    metrics = {
        "bm25": {
            "mrr10": round(mrr, 4),
            "recall1000": round(recall, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "candidates": TOP_K,
        }
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def evaluate(results, qrels, k_mrr=10, k_recall=1000):
    mrr_scores = []
    recall_scores = []
    for qid, ranked in results.items():
        relevant = set(qrels.get(qid, []))
        if not relevant:
            continue
        # MRR@k
        mrr = 0.0
        for rank, (pid, _) in enumerate(ranked[:k_mrr], 1):
            if pid in relevant:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)
        # Recall@k
        retrieved = {pid for pid, _ in ranked[:k_recall]}
        recall_scores.append(len(relevant & retrieved) / len(relevant))
    return np.mean(mrr_scores), np.mean(recall_scores)


if __name__ == "__main__":
    main()
