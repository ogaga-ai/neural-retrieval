"""
03_biencoder_rerank.py

Stage 2: Bi-encoder re-ranking of BM25 top-1000 candidates.

Model: sentence-transformers/msmarco-distilbert-base-v4
- Fine-tuned on MS MARCO with contrastive loss (multiple negatives ranking)
- Encodes query and passage independently into 768-dim vectors
- Similarity = dot product of normalized embeddings

Key optimization: pre-encode ALL corpus passages once, then re-rank
BM25 candidates by indexing into the pre-computed embedding matrix.
This is the correct production approach -- passage embeddings are
computed offline and cached; only query encoding happens at serving time.

Speed/quality tradeoff vs cross-encoder:
  Bi-encoder:    ~5-15ms per query  (passage embeddings pre-computed)
  Cross-encoder: ~100-500ms per query (query+passage must be encoded jointly)
"""

import os
import json
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

BM25_RESULTS_PATH = os.path.join(RESULTS_DIR, "bm25_top1000.json")
BIENC_RESULTS_PATH = os.path.join(RESULTS_DIR, "biencoder_top100.json")
CORPUS_EMB_PATH = os.path.join(DATA_DIR, "corpus_embeddings_bienc.npy")

MODEL_NAME = "sentence-transformers/msmarco-distilbert-base-v4"
TOP_K_OUT = 100


def main():
    print("Loading data...")
    corpus_df = pd.read_csv(os.path.join(DATA_DIR, "corpus.csv"))
    queries_df = pd.read_csv(os.path.join(DATA_DIR, "queries.csv"))
    with open(os.path.join(DATA_DIR, "qrels.json")) as f:
        qrels = json.load(f)
    with open(BM25_RESULTS_PATH) as f:
        bm25_results = json.load(f)

    pids = corpus_df["passage_id"].tolist()
    texts = corpus_df["text"].tolist()
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}

    print(f"Loading bi-encoder: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # Pre-encode all corpus passages once
    if os.path.exists(CORPUS_EMB_PATH):
        print("Loading cached corpus embeddings...")
        corpus_embs = np.load(CORPUS_EMB_PATH)
    else:
        print(f"Encoding {len(texts)} corpus passages (one-time, ~2 min on CPU)...")
        corpus_embs = model.encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True
        )
        np.save(CORPUS_EMB_PATH, corpus_embs)
        print(f"  Saved corpus embeddings to {CORPUS_EMB_PATH}")

    print(f"\nRunning bi-encoder re-ranking (BM25 top-1000 -> top-{TOP_K_OUT})...")
    results = {}
    latencies = []

    queries_list = queries_df.to_dict("records")
    for i, row in enumerate(queries_list):
        qid = str(row["query_id"])
        query = row["query"]

        candidates = bm25_results.get(qid, [])[:1000]
        if not candidates:
            results[qid] = []
            continue

        t0 = time.time()

        # Encode query only (passage embeddings already computed)
        q_emb = model.encode(query, normalize_embeddings=True, show_progress_bar=False)

        # Index into pre-computed corpus embeddings
        cand_pids = [pid for pid, _ in candidates]
        cand_idx = [pid_to_idx[pid] for pid in cand_pids if pid in pid_to_idx]
        cand_embs = corpus_embs[cand_idx]

        # Score = dot product (both normalized -> cosine similarity)
        scores = cand_embs @ q_emb
        top_idx = np.argsort(scores)[::-1][:TOP_K_OUT]
        ranked = [(cand_pids[j], float(scores[j])) for j in top_idx]

        latency_ms = (time.time() - t0) * 1000
        results[qid] = ranked
        latencies.append(latency_ms)

        if (i + 1) % 100 == 0:
            print(
                f"  {i+1}/{len(queries_list)} queries  "
                f"avg latency {np.mean(latencies):.1f} ms"
            )

    with open(BIENC_RESULTS_PATH, "w") as f:
        json.dump(results, f)
    print(f"\nSaved bi-encoder results to {BIENC_RESULTS_PATH}")

    mrr, recall = evaluate(results, qrels, k_mrr=10, k_recall=100)
    avg_lat = np.mean(latencies)
    print(f"\n--- Bi-Encoder Stage 2 Results ---")
    print(f"  MRR@10       : {mrr:.4f}")
    print(f"  Recall@100   : {recall:.4f}")
    print(f"  Avg latency  : {avg_lat:.2f} ms/query  (query encoding only)")

    metrics_path = os.path.join(RESULTS_DIR, "stage_metrics.json")
    with open(metrics_path) as f:
        metrics = json.load(f)
    metrics["biencoder"] = {
        "mrr10": round(mrr, 4),
        "recall100": round(recall, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "candidates": TOP_K_OUT,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def evaluate(results, qrels, k_mrr=10, k_recall=100):
    mrr_scores, recall_scores = [], []
    for qid, ranked in results.items():
        relevant = set(qrels.get(qid, []))
        if not relevant:
            continue
        mrr = 0.0
        for rank, (pid, _) in enumerate(ranked[:k_mrr], 1):
            if pid in relevant:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)
        retrieved = {pid for pid, _ in ranked[:k_recall]}
        recall_scores.append(len(relevant & retrieved) / len(relevant))
    return np.mean(mrr_scores), np.mean(recall_scores)


if __name__ == "__main__":
    main()
