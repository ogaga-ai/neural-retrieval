# Multi-Stage Neural Retrieval Pipeline

Three-stage retrieval system on SQuAD v1.1 using BM25, a MS MARCO fine-tuned bi-encoder, and a MS MARCO fine-tuned cross-encoder. The cross-encoder achieves MRR@10 = 0.8251 — a +32.8% relative improvement over the BM25 baseline.

## Results

| Stage | Model | MRR@10 | Recall | Candidates Out | Avg Latency |
|---|---|---|---|---|---|
| Stage 1 — BM25 | Sparse retrieval | 0.6214 | 0.972 @1000 | 1000 | 5.1 ms |
| Stage 2 — Bi-Encoder | msmarco-distilbert-base-v4 | 0.6449 | 0.964 @100 | 100 | 18.5 ms |
| Stage 3 — Cross-Encoder | ms-marco-MiniLM-L-6-v2 | **0.8251** | 0.962 @10 | 10 | 4586 ms |

The cascade design preserves recall (97.2% → 96.4% → 96.2%) while dramatically improving precision at each stage.

## Why Three Stages

Each stage makes a different speed/quality tradeoff:

**Stage 1 — BM25 (5 ms/query)**
Fast keyword matching over the full corpus. High recall, moderate precision. Produces 1000 candidates per query for re-ranking.

**Stage 2 — Bi-Encoder (18 ms/query, excluding offline indexing)**
Encodes query and passages independently into dense vectors. Passage embeddings are pre-computed offline — only query encoding happens at serving time. Re-ranks BM25 top-1000 down to top-100. Model fine-tuned on MS MARCO with contrastive loss.

**Stage 3 — Cross-Encoder (4.6 s/query on CPU)**
Jointly encodes [query, passage] pairs through a BERT model, producing a single relevance score. Cannot pre-compute passage representations — applied only to top-100 candidates to keep overall latency acceptable. This joint encoding is why it dramatically outperforms the bi-encoder. In production, GPU inference reduces latency to ~50-100 ms.

## Architecture

```
Query
  |
  v
[Stage 1] BM25
  Tokenize + score all 2,000 passages
  5 ms/query
  Output: top-1,000 candidates (Recall@1000 = 97.2%)
  |
  v
[Stage 2] Bi-Encoder: msmarco-distilbert-base-v4
  Encode query -> 768-dim vector
  Dot product against pre-computed passage embeddings
  18 ms/query (query encode + vector ops only)
  Output: top-100 candidates (Recall@100 = 96.4%)
  |
  v
[Stage 3] Cross-Encoder: ms-marco-MiniLM-L-6-v2
  Jointly encode [query, passage] through BERT -> relevance score
  4.6 s/query on CPU (~50 ms on GPU)
  Output: top-10 final results (Recall@10 = 96.2%)

MRR@10: 0.6214 -> 0.6449 -> 0.8251  (+32.8% over BM25)
```

## Bi-Encoder vs Cross-Encoder

```
Bi-Encoder:
  query  -> [Encoder] -> q_emb (768d)
  doc    -> [Encoder] -> d_emb (768d)   score = q_emb . d_emb
  (independent — passage embeddings cached offline)

Cross-Encoder:
  [query, doc] -> [BERT] -> relevance_score
  (joint — cannot cache, but captures query-passage interactions)
```

The cross-encoder's MRR@10 jump from 0.6449 to 0.8251 demonstrates exactly why joint encoding matters: the model can directly attend between query and passage tokens, catching relevance signals that independent embeddings miss.

## Models

Both neural models are fine-tuned on **MS MARCO Passage Ranking** — the industry-standard benchmark for passage retrieval used by Microsoft, Google, and Meta to evaluate their search systems.

- Bi-encoder: `sentence-transformers/msmarco-distilbert-base-v4` — trained with Multiple Negatives Ranking Loss on MS MARCO
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` — trained with pointwise binary relevance labels on MS MARCO

## Repository Structure

```
neural-retrieval/
├── 01_prepare_data.py           # SQuAD corpus + query extraction
├── 02_bm25_retrieval.py         # Stage 1: BM25 top-1000
├── 03_biencoder_rerank.py       # Stage 2: bi-encoder top-100
├── 04_crossencoder_rerank.py    # Stage 3: cross-encoder top-10
├── 05_evaluate_and_visualize.py # Metrics + figures
├── data/
│   ├── corpus.csv
│   ├── queries.csv
│   ├── qrels.json
│   ├── bm25_index.pkl
│   └── corpus_embeddings_bienc.npy
└── results/
    ├── final_metrics.csv
    ├── fig1_mrr_comparison.png
    ├── fig2_latency_tradeoff.png
    └── fig3_recall_funnel.png
```

## Setup

```bash
pip install rank-bm25 sentence-transformers faiss-cpu datasets numpy pandas matplotlib
python 01_prepare_data.py
python 02_bm25_retrieval.py
python 03_biencoder_rerank.py       # ~2 min corpus encoding + ~2 min retrieval
python 04_crossencoder_rerank.py    # ~20 min CPU / ~5 min GPU
python 05_evaluate_and_visualize.py
```

## Production Considerations

- **GPU inference**: cross-encoder latency drops from 4.6 s to ~50 ms on a T4 GPU
- **HNSW index**: replace brute-force FAISS with HNSW for sub-10 ms ANN search at 10M+ vectors
- **SPLADE**: learned sparse retrieval replaces BM25, trained end-to-end for higher recall
- **Distillation**: knowledge distillation from cross-encoder to bi-encoder — trains a fast model to mimic the accurate one

## Limitations

- CPU inference only — cross-encoder latency is impractical for production without GPU
- Corpus size (2,000 passages) is small — recall differences between stages compress at scale
- No fine-tuning on domain-specific data — pre-trained MS MARCO models used as-is

## Author

Ogaga Maxwell Okedi
MS Computer Science, University of Texas at Dallas
MS Chemical Engineering, FAMU-FSU College of Engineering
https://ogaga-ai.github.io · https://github.com/ogaga-ai
