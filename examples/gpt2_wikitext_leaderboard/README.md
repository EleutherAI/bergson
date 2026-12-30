This directory contains YAMLs sufficient to replicate the results in the Bergson finetuning leaderboard. The YAMLs for each method are a good jumping-off point for applying the method to your use case, with sensible configuration values. Reproduce any results by re-running the YAMLS with `bergson <path to YAML>`.

## Methods

The leaderboard setting is GPT-2 fine-tuned on WikiText. See `examples/gpt2_wikitext_leaderboard/1_magic.yaml` to see the training hyperparameters, and reproduce the training run in the CLI with `bergson examples/gpt2_wikitext_leaderboard/1_magic.yaml`. Held-out loss (test chunks 50 onward) dropped from 3.545 to 3.111 over training and the empirical metasmoothness of the training run was 0.989.

Every method scores the same 50 test chunks (`test[0:50]`). We report the QLD and mean LDS. LDS is the per-query Spearman correlation between a method's summed scores and the measured query-loss change over 100 random leave-1%-out retrains (mean over queries, 95% CI from a 10k bootstrap over subsets); the proponent QLD is the mean increase in query loss after retraining without the query's top 1% (46) training chunks by that method's scores (95% CI from a 10k bootstrap over queries).

## Results

| method | proponent QLD | 95% CI | LDS | 95% CI | median | min | max | queries p<.05 |
|---|---|---|---|---|---|---|---|---|
| MAGIC (per-query) | 0.100 | [0.090, 0.112] | 0.931 | [0.925, 0.936] | 0.933 | 0.804 | 0.970 | 50/50 |
| Unrolled Gauss-Newton | 0.084 | [0.072, 0.096] | 0.819 | [0.806, 0.829] | 0.829 | 0.651 | 0.912 | 50/50 |
| MAGIC (cross-seed) | 0.098 | [0.087, 0.110] | 0.829 | [0.815, 0.840] | 0.836 | 0.658 | 0.932 | 50/50 |
| ASTRA-SOURCE (Adam) | 0.077 | [0.066, 0.090] | 0.702 | [0.683, 0.718] | 0.704 | 0.524 | 0.847 | 50/50 |
| EKFAC + CG | 0.077 | [0.066, 0.089] | 0.685 | [0.664, 0.702] | 0.699 | 0.457 | 0.805 | 50/50 |
| EKFAC + ASTRA | 0.076 | [0.064, 0.089] | 0.605 | [0.581, 0.625] | 0.614 | 0.201 | 0.811 | 50/50 |
| Eigenvalue-corrected Shampoo + ASTRA | 0.072 | [0.061, 0.085] | 0.625 | [0.604, 0.643] | 0.644 | 0.095 | 0.805 | 49/50 |
| EKFAC + ASTRA (exact replication) | 0.071 | [0.060, 0.084] | 0.629 | [0.607, 0.647] | 0.646 | 0.435 | 0.786 | 50/50 |
| Eigenvalue-corrected Shampoo | 0.071 | [0.060, 0.082] | 0.517 | [0.491, 0.539] | 0.532 | 0.294 | 0.703 | 50/50 |
| SOURCE (Adam) | 0.071 | [0.060, 0.084] | 0.473 | [0.446, 0.498] | 0.466 | 0.120 | 0.676 | 49/50 |
| EKFAC (training gradient) | 0.071 | [0.060, 0.084] | 0.458 | [0.429, 0.483] | 0.456 | 0.110 | 0.685 | 49/50 |
| EKFAC | 0.070 | [0.058, 0.082] | 0.454 | [0.426, 0.479] | 0.453 | 0.095 | 0.664 | 49/50 |
| KFAC | 0.067 | [0.056, 0.080] | 0.420 | [0.391, 0.446] | 0.412 | 0.041 | 0.646 | 48/50 |
| LiSSA (Gauss-Newton Hessian) | 0.065 | [0.054, 0.076] | 0.572 | [0.549, 0.592] | 0.572 | 0.391 | 0.783 | 50/50 |
| BM25 | 0.062 | [0.048, 0.076] | 0.220 | [0.185, 0.252] | 0.253 | -0.168 | 0.486 | 28/50 |
| EKFAC (training gradient, base model factors) | 0.062 | [0.050, 0.074] | 0.353 | [0.322, 0.380] | 0.349 | 0.021 | 0.600 | 45/50 |
| [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-27b-pt) SAE feature similarity | 0.053 | [0.040, 0.067] | 0.165 | [0.129, 0.200] | 0.162 | -0.101 | 0.427 | 22/50 |
| [Qwen3-Embedding-8B](https://huggingface.co/spaces/mteb/leaderboard) semantic search | 0.049 | [0.038, 0.061] | 0.132 | [0.093, 0.169] | 0.132 | -0.119 | 0.483 | 17/50 |
| Jina v5 semantic search | 0.046 | [0.035, 0.059] | 0.124 | [0.087, 0.160] | 0.115 | -0.108 | 0.483 | 11/50 |
| TrackStar (no optimizer correction, projection 64) | 0.045 | [0.036, 0.055] | 0.276 | [0.252, 0.299] | 0.280 | -0.017 | 0.487 | 42/50 |
| TrackStar (Adam, projection 64) | 0.043 | [0.034, 0.052] | 0.242 | [0.216, 0.267] | 0.249 | -0.072 | 0.392 | 36/50 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) LLM judge | 0.042 | [0.031, 0.054] | 0.109 | [0.073, 0.143] | 0.082 | -0.100 | 0.470 | 11/50 |
| KFAC (P-SIFT, SRHT projection 131072) | 0.041 | [0.031, 0.052] | 0.195 | [0.167, 0.221] | 0.198 | -0.110 | 0.464 | 26/50 |
| EKFAC (P-SIFT, SRHT projection 131072) | 0.041 | [0.031, 0.052] | 0.189 | [0.160, 0.216] | 0.200 | -0.106 | 0.444 | 25/50 |
| TrackStar (no optimizer correction, projection 32) | 0.035 | [0.027, 0.044] | 0.194 | [0.171, 0.216] | 0.195 | -0.098 | 0.455 | 25/50 |
| TrackStar (Adam, projection 32) | 0.032 | [0.025, 0.041] | 0.182 | [0.156, 0.209] | 0.191 | -0.074 | 0.458 | 24/50 |
| TRAK (8-model ensemble) | 0.032 | [0.024, 0.040] | 0.138 | [0.111, 0.165] | 0.141 | -0.131 | 0.430 | 13/50 |
| SOURCE | 0.022 | [0.017, 0.027] | 0.165 | [0.138, 0.191] | 0.171 | -0.120 | 0.419 | 16/50 |
| TrackStar (no optimizer correction, projection 16) | 0.022 | [0.016, 0.028] | 0.120 | [0.090, 0.149] | 0.116 | -0.091 | 0.314 | 12/50 |
| Gradient cosine similarity | 0.021 | [0.016, 0.027] | 0.156 | [0.131, 0.181] | 0.154 | -0.142 | 0.396 | 15/50 |
| TrackStar (Adam, projection 16) | 0.020 | [0.014, 0.026] | 0.114 | [0.084, 0.143] | 0.087 | -0.104 | 0.330 | 13/50 |
| Gradient dot product (training gradient) | 0.020 | [0.015, 0.024] | 0.147 | [0.119, 0.174] | 0.145 | -0.108 | 0.386 | 15/50 |
| Gradient dot product | 0.019 | [0.015, 0.024] | 0.156 | [0.130, 0.180] | 0.151 | -0.138 | 0.390 | 16/50 |
| Projected gradient cosine similarity | 0.016 | [0.012, 0.020] | 0.132 | [0.103, 0.159] | 0.133 | -0.214 | 0.360 | 13/50 |
| Activation similarity (activation covariance preconditioner) | 0.055 | [0.043, 0.069] | 0.157 | [0.120, 0.192] | 0.152 | -0.110 | 0.476 | 19/50 |
| Activation similarity (activation covariance preconditioner, projection 64) | 0.055 | [0.043, 0.069] | 0.152 | [0.116, 0.187] | 0.158 | -0.123 | 0.465 | 20/50 |
| Activation similarity | 0.049 | [0.037, 0.063] | 0.110 | [0.070, 0.149] | 0.106 | -0.137 | 0.361 | 11/50 |

## Notes on the Methods

Unrolled Gauss-Newton is `unrolled_gauss_newton.yaml`, which runs `bergson gnh-unroll` over the `1_magic.yaml` run's checkpoints.

MAGIC (cross-seed) applies the seed-42 MAGIC scores to retrains with seed 43 (different data order and dropout): its LDS uses the same 100 subsets retrained at seed 43 and its QLD retrains the proponent filters at seed 43.

The training gradient rows score each training chunk with the gradients it had during the training run instead of its gradient at the final model. `every_step.yaml` repeats the training run saving the weights before every step, and `training_gradients.py` scores each step's 256 chunks at that step's weights against the final model's query gradients (those of `ekfac.yaml`), then sums each chunk's four scores, one per epoch. Gradient dot product (training gradient) uses no Hessian, EKFAC (training gradient) applies the factors and damping of `ekfac.yaml` to the query, and the base model factors row applies factors fit on `gpt2` before fine-tuning (`ekfac_base_model.yaml`) with the same damping.

KFAC is `kfac.yaml`: the Kronecker factors and damping of `ekfac.yaml` without the eigenvalue correction (`ev_correction: false`), so the two rows isolate what the correction adds.

EKFAC + ASTRA takes queries 15 and 44 from the lr 1e-6 step of `ekfac_astra.yaml` (`ekfac_astra_scores.yaml`).

The ASTRA lr should be tuned on the query.

ASTRA-SOURCE (Adam) is `astra_source.yaml`: the SOURCE (Adam) row with each segment's EKFAC solve refined by 300 ASTRA steps (momentum 0.9, 16 chunks per step, step size decayed by 0.9 every 100 steps). Its step size 1e-4 has the lowest mean final / |step-0| ASTRA objective on the held-out queries `test[50:60]` among 3e-3, 1e-3, 3e-4, 1e-4, 3e-5 and 1e-5; the three larger values diverged on some held-out queries. On the 50 scored queries every solve ended below its starting objective.

LiSSA is `lissa.yaml`, the influence function of Bae et al. (2022): each query's damped Gauss-Newton Hessian inverse `(G + 0.01 I)^-1 q`, estimated by LiSSA with the paper's Transformer settings (5,000 terms, 5 repeats) on fresh 8-chunk batches, with each chunk's loss the mean over its tokens as in the paper; the scale 50 is the smallest of the paper's grid (10 to 500) that stays bounded over 5,000 terms (10 and 25 diverge on some queries). At depth 5,000 the estimates have not fully converged: their norm still changes by 5.8% (median) over the last 500 terms. It ran 25.4 h on 8 A40s.

KFAC (P-SIFT, SRHT projection 131072) and EKFAC (P-SIFT, SRHT projection 131072) are `kfac_psift.yaml` and `ekfac_psift.yaml`: the factors and damping of `kfac.yaml` and `ekfac.yaml`, with `H^-1/2` applied to both the training and query gradients, each module's result sketched by a subsampled randomized Hadamard transform and summed into one 131072-entry vector, and the two sketches scored by their dot product. Without projection these scores equal the KFAC and EKFAC scores (largest difference 1.3e-7 of the largest score).

The sketch adds noise of standard deviation `sqrt(E(z,z) E(q,q) / k)` to each influence `E(z,q) = g_z^T H^-1 g_q`, so the projection size needed depends on the normalized influence `rho(z,q) = E(z,q) / sqrt(E(z,z) E(q,q))`. Over the 4,608 training chunks and 50 queries, `|rho|` has median 0.00074 (KFAC) and 0.00063 (EKFAC), 99.9th percentile 0.012 and maximum 0.072 for both. A query's top 1% of chunks by influence have median `|rho|` 0.0052 [0.0048, 0.0057] (KFAC) and 0.0050 [0.0046, 0.0055] (EKFAC), 95% CIs over queries. The table gives, for each projection size k, the fraction of each query's top 1% whose `|rho|` exceeds the Bonferroni threshold `z_{1-0.05/(2N)} sqrt((1 + rho^2) / k)` with `N = 4,608`, and the measured LDS. The measured noise matched the prediction at every k (ratio of standard deviations 0.995 to 1.003).

| k | KFAC: top 1% detected | KFAC LDS | EKFAC: top 1% detected | EKFAC LDS |
|---|---|---|---|---|
| 4096 | 0.000 [0.000, 0.001] | 0.070 [0.040, 0.099] | 0.000 [0.000, 0.001] | 0.051 [0.023, 0.077] |
| 16384 | 0.005 [0.002, 0.009] | 0.098 [0.066, 0.127] | 0.005 [0.002, 0.009] | 0.099 [0.071, 0.125] |
| 65536 | 0.044 [0.029, 0.062] | 0.165 [0.138, 0.190] | 0.042 [0.027, 0.059] | 0.138 [0.109, 0.163] |
| 131072 | 0.090 [0.063, 0.120] | 0.195 [0.167, 0.221] | 0.087 [0.061, 0.117] | 0.189 [0.160, 0.216] |
| 262144 | 0.176 [0.130, 0.225] | 0.244 [0.211, 0.273] | 0.170 [0.124, 0.219] | 0.237 [0.206, 0.266] |
| 1048576 | 0.633 [0.550, 0.714] | 0.362 [0.333, 0.389] | 0.578 [0.496, 0.660] | 0.353 [0.323, 0.379] |

Unprojected KFAC and EKFAC have LDS 0.420 [0.391, 0.446] and 0.454 [0.426, 0.479]. The index stores one 131072-entry float32 vector per chunk (2.4 GB). Applying `H^-1` to the query only and storing the raw training gradients makes the noise scale with `||g_z|| ||H^-1 g_q||` instead: at k = 1048576 that detects 0.084 [0.058, 0.112] of the top 1% and reaches LDS 0.195 [0.168, 0.221].

TrackStar is swept over projection dims 16/32/64 (per-module random projection of the gradients), plain and Adam-normalized.

TRAK follows Park et al. (2023): eight GPT-2 models trained on independent random 50% subsets of the training set (`trak_ensemble/train_s*.yaml`, seeds 101-104), scored by `trak.yaml` with one global random projection (dim 4096, a different seed per member) of the negative log-odds gradients whitened by the undamped Gram over the training set, each member's scores scale-normalized by the mean absolute entry of its inverse Gram, averaged, and weighted by the members' mean 1 - p.

Gradient cosine similarity is `gradient_cosine.yaml`: bergson `build` of the query gradients and `score` of the training chunks, unprojected and unit-normalized with no Hessian, so each score is the cosine between a training chunk's gradient and a query's over the attributed modules. Projected gradient cosine similarity (the projected steps of the same yaml) is the same with the gradients random-projected per module first, i.e. TrackStar without preconditioning. Gradient dot product is `gradient_dot.yaml`: the gradient cosine pipeline without unit normalization, so each score is the raw inner product of a training chunk's gradient and a query's.

The six gradient-free baselines come from `examples/gpt2_wikitext_leaderboard/gradient_free_baselines` run with `--bank runs/compare_wikitext/random --query_split "test[0:50]"`: BM25 lexical overlap (`bm25_baseline.py`), semantic search with `jinaai/jina-embeddings-v5-text-small` (`semantic_baseline.py`) and with `Qwen/Qwen3-Embedding-8B` (`qwen3_baseline.py`), cosine similarity between mean Gemma Scope 2 SAE features of `google/gemma-3-27b-pt` after layer 31 (`sae_baseline.py`), cosine similarity between the mean-pooled input activations of the attributed linear modules, per-module L2-normalized and concatenated (`activation_baseline.py`), and an LLM judge (`llm_judge_baseline.py`) that asks `Qwen/Qwen3-8B` (thinking disabled) whether training on a chunk would make a language model better at predicting the query and scores the pair by the log-odds of its first answer token, log p(Yes) - log p(No). The activation covariance preconditioner rows multiply each module's pooled activations by (A + 0.1 mean(eig A) I)^-1/2 before normalizing, with A the module's activation factor from `ekfac.yaml` (`--hessian runs/compare_wikitext/ekfac/hessian/kfac`), and the projected row then applies bergson's per-module random projection to 64 dimensions (`--projection_dim 64`).

## Reproducibility

To reproduce (run the numbered yamls first):

```bash
bergson examples/gpt2_wikitext_leaderboard/1_magic.yaml       # train, MAGIC scores, the retrain bank
bergson examples/gpt2_wikitext_leaderboard/2_interval.yaml    # evenly spaced checkpoints for SOURCE and the scored model
python -c "from bergson.utils.trainer_export import export_checkpoints; export_checkpoints('runs/compare_wikitext/interval', steps=[72])"
bergson examples/gpt2_wikitext_leaderboard/ekfac.yaml
bergson examples/gpt2_wikitext_leaderboard/ekfac_astra_cg.yaml
bergson examples/gpt2_wikitext_leaderboard/ekfac_astra_exact_replication.yaml
mkdir -p runs/compare_wikitext/ekfac_astra_lr1e-6 && ln -s ../ekfac_astra/hessian runs/compare_wikitext/ekfac_astra_lr1e-6/hessian
bergson examples/gpt2_wikitext_leaderboard/ekfac_astra.yaml
python examples/gpt2_wikitext_leaderboard/replace_query_rows.py runs/compare_wikitext/ekfac_astra/astra_query runs/compare_wikitext/ekfac_astra_lr1e-6/astra_query runs/compare_wikitext/ekfac_astra/astra_query_merged 15 44
bergson examples/gpt2_wikitext_leaderboard/ekfac_astra_scores.yaml
bergson examples/gpt2_wikitext_leaderboard/lissa.yaml
bergson examples/gpt2_wikitext_leaderboard/shampoo_astra.yaml
bergson examples/gpt2_wikitext_leaderboard/kfac.yaml
bergson examples/gpt2_wikitext_leaderboard/kfac_psift.yaml
bergson examples/gpt2_wikitext_leaderboard/ekfac_psift.yaml
bergson examples/gpt2_wikitext_leaderboard/shampoo.yaml
bergson examples/gpt2_wikitext_leaderboard/trackstar.yaml       # projection 16/32/64
bergson examples/gpt2_wikitext_leaderboard/trackstar_adam.yaml  # projection 16/32/64
bergson examples/gpt2_wikitext_leaderboard/source.yaml          # plain and Adam-preconditioned
bergson examples/gpt2_wikitext_leaderboard/astra_source.yaml    # Adam-preconditioned SOURCE refined by ASTRA
for i in 0 1 2 3; do bergson examples/gpt2_wikitext_leaderboard/trak_ensemble/train_s$i.yaml; done           # eight 50%-subset models
bergson examples/gpt2_wikitext_leaderboard/trak.yaml                # scores the eight subset models and averages them
bergson examples/gpt2_wikitext_leaderboard/gradient_cosine.yaml # full and projected gradients
bergson examples/gpt2_wikitext_leaderboard/gradient_dot.yaml    # unnormalized gradient dot products
bergson examples/gpt2_wikitext_leaderboard/every_step.yaml      # the training run again, saving the weights before every step
python -c "from bergson.utils.trainer_export import export_checkpoints; export_checkpoints('runs/compare_wikitext/every_step')"
bergson examples/gpt2_wikitext_leaderboard/ekfac_base_model.yaml
python examples/gpt2_wikitext_leaderboard/training_gradients.py stream
python examples/gpt2_wikitext_leaderboard/training_gradients.py score --name training_gradient_dot
python examples/gpt2_wikitext_leaderboard/training_gradients.py score --name training_gradient_ekfac --hessian runs/compare_wikitext/ekfac/hessian/kfac
python examples/gpt2_wikitext_leaderboard/training_gradients.py score --name training_gradient_ekfac_base_model --hessian runs/compare_wikitext/ekfac_base_model/hessian/kfac
for n in dot ekfac ekfac_base_model; do python examples/gpt2_wikitext_leaderboard/training_gradients.py combine --name training_gradient_$n; done
bergson examples/gpt2_wikitext_leaderboard/magic_seed43.yaml
bergson examples/gpt2_wikitext_leaderboard/unrolled_gauss_newton.yaml
bergson examples/gpt2_wikitext_leaderboard/metasmoothness.yaml
for b in bm25 semantic qwen3 sae activation llm_judge; do   # writes baselines/${b}_scores/scores
  python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.${b}_baseline --bank runs/compare_wikitext/random --query_split "test[0:50]" --out runs/compare_wikitext/baselines
done
for p in 0 64; do   # writes baselines/activation_ekfac_scores and baselines/activation_ekfac_p64_scores
  python -m examples.gpt2_wikitext_leaderboard.gradient_free_baselines.activation_baseline --bank runs/compare_wikitext/random --query_split "test[0:50]" --out runs/compare_wikitext/baselines --hessian runs/compare_wikitext/ekfac/hessian/kfac --projection_dim $p
done
for f in magic magic_seed43 unrolled_gauss_newton ekfac lissa ekfac_astra_cg ekfac_astra_exact_replication ekfac_astra kfac kfac_psift ekfac_psift shampoo trak_ens gradient_dot trackstar trackstar_adam source gradient_cosine bm25 semantic qwen3 sae activation activation_ekfac activation_ekfac_p64 llm_judge training_gradient_dot training_gradient_ekfac training_gradient_ekfac_base_model; do
  bergson examples/gpt2_wikitext_leaderboard/filters/filter_$f.yaml
done
python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --validation runs/compare_wikitext/random/validation.csv --out runs/compare_wikitext/lds_magic.json
python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --validation runs/compare_wikitext/magic_seed43/validation.csv --out runs/compare_wikitext/lds_magic_seed43.json
for m in ekfac lissa ekfac_astra_cg ekfac_astra_exact_replication ekfac_astra kfac kfac_psift ekfac_psift shampoo trackstar_p16 trackstar_p32 trackstar_p64 trackstar_adam_p16 trackstar_adam_p32 trackstar_adam_p64 gradient_cosine gradient_cosine_projected gradient_dot; do python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --sign grad --scores runs/compare_wikitext/$m/scores --bank runs/compare_wikitext/random --out runs/compare_wikitext/lds_$m.json; done
python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --sign grad --scores runs/compare_wikitext/trak/scores --bank runs/compare_wikitext/random --out runs/compare_wikitext/lds_trak_ens.json
for b in bm25 semantic qwen3 sae activation activation_ekfac activation_ekfac_p64 llm_judge; do python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --sign loss --scores runs/compare_wikitext/baselines/${b}_scores/scores --bank runs/compare_wikitext/random --out runs/compare_wikitext/lds_$b.json; done
for m in unrolled_gauss_newton source source_adam astra_source_adam training_gradient_dot training_gradient_ekfac training_gradient_ekfac_base_model; do python examples/gpt2_wikitext_leaderboard/lds_from_bank.py --sign loss --scores runs/compare_wikitext/$m/scores --bank runs/compare_wikitext/random --out runs/compare_wikitext/lds_$m.json; done
python examples/gpt2_wikitext_leaderboard/qld_from_filters.py runs/compare_wikitext runs/compare_wikitext/random
python examples/gpt2_wikitext_leaderboard/lds_tables.py runs/compare_wikitext
```

## Notes

EKFAC, KFAC, Eigenvalue-corrected Shampoo, TRAK, TrackStar and gradient dot-product scores are influence-signed (higher = proponent) and MAGIC, SOURCE, ASTRA-SOURCE and the training gradient rows loss-signed, hence `--sign`; the baseline scripts already write loss-signed matrices (negated similarity), so their score directories need no sign flip. `filters/` reuses the bank's random retrains as the matched control.
