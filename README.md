# RAG Help-Desk with Evals (self-built sample)

Self-built portfolio sample — fictional help docs, no client work, no invented metrics.

Chunking with overlap -> TF-IDF retrieval -> cited extractive answers -> abstention
("routing to a human") when confidence is low, plus an eval harness measuring
recall@k and abstention accuracy. No paid API needed to run/test; production swaps
in embeddings/pgvector and an LLM constrained to cited chunks.

Run: `python3 rag.py` · Tests: 5/5 passing · Sample eval: recall@3 = 1.0, abstention accuracy = 1.0 on 5 cases.
