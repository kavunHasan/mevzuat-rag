# Evaluation report

Generated 2026-12-14 by `python -m mevzuat_rag.report markdown`.

## Retrieval

89 answerable questions from `eval/questions.jsonl`, article level (a split article counts once, at its best chunk). Recall@k for multi-hop questions is the fraction of the required articles found.

| Embedder | Method | R@1 | R@3 | R@5 | R@10 | MRR | s/query |
|---|---|---|---|---|---|---|---|
| intfloat/multilingual-e5-small | BM25 | 61.2 | 80.3 | 88.2 | 93.8 | 0.769 | 0.001 |
| intfloat/multilingual-e5-small | Dense (Qdrant) | 68.5 | 87.1 | 92.1 | 95.5 | 0.840 | 0.025 |
| intfloat/multilingual-e5-small | Hybrid (RRF) | 70.2 | 87.6 | 90.5 | 96.1 | 0.853 | 0.025 |
| intfloat/multilingual-e5-small | Hybrid + rerank | 80.9 | 94.4 | 97.2 | 98.9 | 0.929 | 2.176 |
| e5-small-mevzuat | BM25 | 61.2 | 80.3 | 88.2 | 93.8 | 0.769 | 0.001 |
| e5-small-mevzuat | Dense (Qdrant) | 55.6 | 80.9 | 89.3 | 93.8 | 0.747 | 0.026 |
| e5-small-mevzuat | Hybrid (RRF) | 62.4 | 84.8 | 89.3 | 94.9 | 0.788 | 0.028 |
| e5-small-mevzuat | Hybrid + rerank | 80.9 | 94.4 | 96.1 | 98.3 | 0.929 | 2.228 |

Recall@5 by question type:

| Embedder | Method | direct | definition | xref | multihop |
|---|---|---|---|---|---|
| intfloat/multilingual-e5-small | BM25 | 91.0 (n=67) | 100.0 (n=6) | 68.8 (n=8) | 75.0 (n=8) |
| intfloat/multilingual-e5-small | Dense (Qdrant) | 97.0 (n=67) | 83.3 (n=6) | 68.8 (n=8) | 81.2 (n=8) |
| intfloat/multilingual-e5-small | Hybrid (RRF) | 95.5 (n=67) | 83.3 (n=6) | 68.8 (n=8) | 75.0 (n=8) |
| intfloat/multilingual-e5-small | Hybrid + rerank | 98.5 (n=67) | 100.0 (n=6) | 87.5 (n=8) | 93.8 (n=8) |
| e5-small-mevzuat | BM25 | 91.0 (n=67) | 100.0 (n=6) | 68.8 (n=8) | 75.0 (n=8) |
| e5-small-mevzuat | Dense (Qdrant) | 94.0 (n=67) | 66.7 (n=6) | 75.0 (n=8) | 81.2 (n=8) |
| e5-small-mevzuat | Hybrid (RRF) | 94.0 (n=67) | 83.3 (n=6) | 68.8 (n=8) | 75.0 (n=8) |
| e5-small-mevzuat | Hybrid + rerank | 98.5 (n=67) | 100.0 (n=6) | 81.2 (n=8) | 87.5 (n=8) |

## Embedding fine-tuning

multilingual-e5-small fine-tuned on 2966 synthetic question→article pairs from tbk, is, tkhk, garanti, yillik-izin; 1 epoch, batch 32, lr 3e-05, InfoNCE with in-batch + BM25 hard negatives, 24.2 min on CPU (torch 2.15.0+cpu). Held out: kvkk, kvkk-imha, mesafeli (297 synthetic pairs, never seen in training), searched against the whole corpus.

| Set | Model | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| held-out laws | base | 48.8 | 69.0 | 78.8 | 0.570 |
| held-out laws | fine-tuned | 56.9 | 78.5 | 87.2 | 0.666 |
| training laws (sample) | base | 64.6 | 82.5 | 87.5 | 0.724 |
| training laws (sample) | fine-tuned | 80.1 | 91.9 | 93.9 | 0.855 |

Held-out by query source:

| Source | Base R@5 | Fine-tuned R@5 | Base MRR | Fine-tuned MRR |
|---|---|---|---|---|
| cloze | 74.0 | 87.4 | 0.592 | 0.737 |
| definition | 25.0 | 37.5 | 0.157 | 0.221 |
| title | 94.9 | 96.9 | 0.844 | 0.901 |

## Answers

Citation precision: cited articles that are gold. Citation recall: gold articles cited (any one for 'any' questions). Facts: expected facts (durations, numbers, key terms) present in the answer. Faithfulness: answer sentences the citation verifier accepted, before removal. Abstention: on the 12 unanswerable questions vs. the 89 answerable ones.

| Provider | Mode | Answered | Cit. precision | Cit. recall | Facts | Faithfulness | Abstain P | Abstain R | Answerable abstained | Tool calls/q |
|---|---|---|---|---|---|---|---|---|---|---|
| extractive | agent | 87/101 | 57.9 | 86.8 | 75.9 | 99.6 | 84.6 | 91.7 | 2 | 0.95 |
| extractive | rag | 87/101 | 57.9 | 86.8 | 77.0 | 99.6 | 84.6 | 91.7 | 2 | 0.00 |

Abstention threshold: rerank logit -0.37, chosen on the odd-numbered half of the questions (F1 0.91) and reported on the even half: F1 0.86, precision 0.75, recall 1.00.
