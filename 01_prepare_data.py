"""
01_prepare_data.py

Prepare the retrieval benchmark corpus and queries.

Uses SQuAD v1.1 validation set (already cached from HuggingFace):
  - 2,000 unique context passages as the document corpus
  - 500 questions as queries with ground-truth passage relevance

The three retrieval stages (BM25, bi-encoder, cross-encoder) are all
evaluated on this corpus. The bi-encoder and cross-encoder models used
in stages 2 and 3 are fine-tuned on MS MARCO passage ranking -- the
standard industry benchmark for passage retrieval.
"""

import os
import json

import numpy as np
import pandas as pd
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_DOCS = 2000
N_QUERIES = 500


def main():
    print("Loading SQuAD v1.1 validation set...")
    dataset = load_dataset("squad", split="validation")
    print(f"  {len(dataset)} examples loaded.")

    seen_contexts = {}
    corpus = {}
    passage_counter = 0

    queries = []
    qrels = {}

    for example in dataset:
        ctx = example["context"]
        if ctx not in seen_contexts:
            if len(corpus) >= N_DOCS:
                continue
            pid = f"p{passage_counter}"
            seen_contexts[ctx] = pid
            corpus[pid] = ctx
            passage_counter += 1

        pid = seen_contexts[ctx]
        qid = example["id"]
        query_text = example["question"]

        if len(queries) < N_QUERIES and qid not in {q["query_id"] for q in queries}:
            queries.append({"query_id": qid, "query": query_text})
            qrels[qid] = [pid]

        if len(queries) >= N_QUERIES and len(corpus) >= N_DOCS:
            break

    print(f"  Corpus size  : {len(corpus)} passages")
    print(f"  Queries      : {len(queries)}")
    print(
        f"  Avg passage length (words): "
        f"{np.mean([len(t.split()) for t in corpus.values()]):.1f}"
    )

    pd.DataFrame(list(corpus.items()), columns=["passage_id", "text"]).to_csv(
        os.path.join(DATA_DIR, "corpus.csv"), index=False
    )
    pd.DataFrame(queries).to_csv(os.path.join(DATA_DIR, "queries.csv"), index=False)
    with open(os.path.join(DATA_DIR, "qrels.json"), "w") as f:
        json.dump(qrels, f)

    print("\nDataset ready.")
    print(f"  Saved corpus.csv, queries.csv, qrels.json to {DATA_DIR}")


if __name__ == "__main__":
    main()
