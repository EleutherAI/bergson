# Gradient-free attribution baselines

Text similarity baselines evaluated by mean LDS over 50 test queries.

- `bm25_baseline.py` — BM25 lexical overlap: term overlap, no model or embedding.
- `dsir_baseline.py` — DSIR importance weights: hashed-n-gram likelihood ratio of the query set against the training corpus (Xie et al., 2023).
- `activation_baseline.py` — activation similarity: each doc is the mean-pooled input activation to every linear matrix of the model, L2-normalized per matrix and concatenated, then cosine similarity; `--hessian` whitens each matrix's pooled activations by its EK-FAC activation factor and `--projection_dim` projects them with bergson's per-module random projection.
- `semantic_baseline.py` — semantic search with `jinaai/jina-embeddings-v5-text-small` (asymmetric retrieval query/document prompts; `--model` to swap, e.g. `jinaai/jina-embeddings-v3`).
- `qwen3_baseline.py` — semantic search with `Qwen/Qwen3-Embedding-8B`, a SOTA decoder embedder (`--model` to swap).
- `sae_baseline.py` — sparse autoencoder feature similarity: each doc is the mean of its Gemma Scope 2 residual-stream SAE features (`google/gemma-scope-2-27b-pt`, `resid_post/layer_31_width_262k_l0_medium`) on `google/gemma-3-27b-pt`, then cosine similarity (`--sae_id` to swap).
- `llm_judge_baseline.py` — LLM judge: `Qwen/Qwen3-8B` (thinking disabled, run with vLLM) is asked whether training on a doc would make a language model better at predicting the query, and the pair scores by the log-odds of the first answer token, log p(Yes) - log p(No) (`--model` to swap).

Each produces a `[num_train_docs, num_queries]` score matrix.

## Running

Point a baseline at a re-train bank (written with `save_models=true`); it reads the model and dataset from the bank's `config.yaml`:

```bash
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.bm25_baseline        --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.dsir_baseline        --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.activation_baseline  --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.semantic_baseline    --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.qwen3_baseline       --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.sae_baseline         --bank runs/retrain_bank_path
python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.llm_judge_baseline   --bank runs/retrain_bank_path
```

Omit `--bank` to use the leaderboard's bank (`runs/compare_wikitext/random`, built by `../1_magic.yaml` if missing). `--query_split` sets the query set (default `test[0:50]`, the leaderboard's), `--out` the output dir (default `runs/gradient_free_baselines/`).

## Results

Results are on the [leaderboard](https://bergson.readthedocs.io/en/latest/leaderboard.html).
