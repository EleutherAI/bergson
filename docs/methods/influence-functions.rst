Influence Functions & Preconditioners
=====================================

Influence functions are tools borrowed from logistic regression, where they may be applied to compute the exact leave-one-out effects of training data points on test-time model behavior. In this context they have the formula :math:`g_q H^{-1} g_t^\top`, where :math:`g_q` is the query gradient for the test-time behavior, :math:`g_t` is a training item gradient, and :math:`H` is the Hessian. These quantities are all evaluated on the trained model.

Neural networks do not have invertible Hessians, but it `has been shown <https://arxiv.org/abs/1703.04730>`_ that swapping out the inverse Hessian with a damped inverse Hessian approximation can still noisily predict leave-one-out effects in some cases. Later results showed that leave-one-out effects can also be predicted when the matrices in the `H` position do not approximate the Hessian at all: see the empirical Fisher-based preconditioners used in `TRAK <https://arxiv.org/abs/2303.14186>`_, `LoGra <https://arxiv.org/abs/2405.13954>`_, `TrackStar <https://arxiv.org/html/2410.17413v1>`_, and even simple `gradient cosine similarity <https://openreview.net/pdf?id=fQvVV6UN4p>`_.

Work on the theory of influence functions continues, for example `Mlodozeniec et al. <https://proceedings.neurips.cc/paper_files/paper/2025/file/0e8909cae8248c98279f6cd82074aa6d-Paper-Conference.pdf>`_. But for now, I think applied researchers could do worse than viewing influence functions as simply computing a similarity metric with an empirically useful definition of similarity. Theory that aligns more closely with this view tends to use terms like `kernels, metric matrices <https://proceedings.neurips.cc/paper_files/paper/1998/file/db1915052d15f7815c8b88e879465a1e-Paper.pdf>`_, or `preconditioners <https://docs.modula.systems/algorithms/manifold/>`_.

We offer several such matrices, which we refer to as either Hessians or preconditioners, and expose other hyperparameters such as the inversion damping factor that affect results in tiny models. We also provide gradient unit normalization, which can be interpreted as inducing the normalized linear kernel.

Preconditioners
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Preconditioner
     - Fit Preconditioner in CLI
   * - :ref:`Gradient autocorrelation <methods/influence-functions:Gradient autocorrelation>` (second moment)
     - ``bergson hessian <run_path> --method autocorrelation``
   * - :ref:`KFAC <methods/influence-functions:KFAC>`
     - ``bergson hessian <run_path> --method kfac``
   * - :ref:`TKFAC <methods/influence-functions:TKFAC>`
     - ``bergson hessian <run_path> --method tkfac``
   * - :ref:`EK-FAC <methods/influence-functions:EKFAC>`
     - ``bergson hessian <run_path> --method kfac --hessian_cfg.ev_correction true``
   * - :ref:`Shampoo <methods/influence-functions:Shampoo>`
     - ``bergson hessian <run_path> --method shampoo``
   * - :ref:`Optimizer state <methods/influence-functions:Optimizer state>` (Adam / Adafactor)
     - Load a training buffer with ``--optimizer_state <path>`` on ``build`` / ``score``
   * - Gauss-Newton hessian
     - Not fitted. Apply per-query with ``bergson lissa`` or ASTRA

Refine a Preconditioner with ASTRA
----------------------------------

`ASTRA <https://arxiv.org/abs/2507.14740>`_ refines a query's inverse-Hessian-vector product :math:`(H + D)^{-1} g_q`, where :math:`H` is the Gauss-Newton Hessian estimated on a random batch of training documents per step and :math:`D` is the damping, by momentum SGD on :math:`\tfrac12 x^\top (H + D) x - x^\top g_q`. It starts from an existing Kronecker-factored Hessian approximation like EKFAC and preconditions every step with the factored inverse. It can yield a more accurate inverse-Hessian-vector product, but adds some computation per query.

Enable it in the CLI or in a YAML in the ``influence`` command, by setting ``hessian_pipeline_cfg.astra.num_steps``.

Setting ``astra.solver: cg`` enables an alternative to the canonical ASTRA implementation that uses the CG solver (preconditioned conjugate gradients) on one batch of ``batch_size`` documents.

The ASTRA solver learning rate should be tuned to minimize solver error. The ASTRA paper tunes the solver using a learning rate sweep over 10⁰, . . . , 10⁻⁵ in steps of one order of magnitude, and selects the best learning rate based on the average training loss performance on the same query point over the last 10 iterations. The paper runs ASTRA for 300 iterations, and notes that it tends to converge within 200 iterations. It sets the damping to one over the product of the mean training learning rate and the number of optimizer steps (iterations).

That damping is derived for a model trained with plain SGD. Adam and AdamW step each weight by the learning rate over :math:`\sqrt{\hat v} + \epsilon`, where :math:`\hat v` is the weight's bias-corrected second moment, which is far more than the learning rate when gradients are small. For a model trained with them the paper's damping can be orders of magnitude too large, and a damping far above the Hessian's eigenvalues leaves little of the Hessian in the scores: they approach inner products of gradients. Set ``astra.adam_optimizer_state`` to the training run's optimizer state and ``astra.adam_lr_times_steps`` to its learning rate summed over its optimizer steps to damp each weight by :math:`(\sqrt{\hat v} + \epsilon) / \sum_k \eta_k` instead, and to start the solve from the factored solution with that damping. The second moments are on the scale of the loss the optimizer was given, so set ``astra.adam_loss_scale`` when the Hessian's loss is on another scale, as it is with ``loss_reduction: sum``.

Setting ``astra.factors_on_cpu: true`` holds the Kronecker factors in CPU memory and preconditions one module at a time, for models where the factors and the model don't fit on one GPU together.

Setting ``astra.share_documents: true`` has the processes refine every query together: each holds a copy of the model, takes a share of every batch's documents, and holds the Kronecker factors of a share of the modules. Setting ``astra.gpus_per_process`` above 1 loads each ASTRA process's model with transformers' ``device_map="auto"`` over that many GPUs, for models too large for one GPU's forward and backward. ASTRA then runs one process per ``gpus_per_process`` visible GPUs, each loading the whole model, whatever ``nproc_per_node`` and ``fsdp`` are for the other steps. Transformers divides the layers among a process's GPUs by parameter size and may place a small model on fewer of them.

See ``examples/replications/bae_approx_unrolling_source_replication/wikitext_gpt2_astra.yaml`` and ``examples/gpt2_wikitext_leaderboard/ekfac_astra_cg.yaml``.

Rerank Candidates
--------------------

For applications where only the :math:`k` most influential items are of interest, such as interpretability and data filtering, it's possible to achieve improved accuracy at a low cost by ranking all the documents using a highly efficient method like TrackStar, and then reranking the top :math:`k * n` documents, where n is a free hyperparameter, using a less efficient but more accurate method like EKFAC or EKFAC + ASTRA.

To perform reranking for a query, add a second step to the bergson YAML with the field ``score_cfg.candidates`` set on ``score``, or ``influence``. In this example, ``trackstar`` scores all the rows, and then the influence function scores (reranks) only the 1000 rows TrackStar ranked highest:

.. code-block:: yaml

   steps:
     - trackstar:
         index_cfg: {run_path: runs/two_stage/trackstar, ...}
         ...
     - influence:
         index_cfg: {run_path: runs/two_stage/shampoo, ...}
         hessian_cfg: {method: shampoo, ev_correction: true}
         score_cfg:
           candidates:
             scores: runs/two_stage/trackstar/scores
             top_k: 1000
         ...

The candidates are the union over the earlier run's query columns of each column's ``top_k`` rows (or ``fraction``) at the ``direction`` end. ``scores`` may also be the CSV written by ``bergson query --record``, whose ``Top`` (or ``Bottom``) rows per query are the candidates, the first ``top_k`` of each when set. The Hessian is still fitted on the whole training set. The store has one row per candidate in training order; ``candidates.npy`` beside it holds their training rows, which ``load_scores`` returns as ``candidates``. With ``data.span_column``, each candidate gets its block of span rows.

See ``examples/pretraining_scale_attribution/query_and_rerank.yaml``.

Attribute Tokens
----------------

With ``attribute_tokens``, ``score_cfg.token_influence`` (``approx_unrolling_cfg.token_influence`` for SOURCE) chooses what each per-token row scores. ``output`` and ``gradient`` rows sum to the per-example score.

* ``output`` (the default) scores row ``t`` by the loss on token ``t + 1`` alone, which is the term that loss masking removes. This is the output token influence of `Studying Large Language Model Generalization with Influence Functions <https://arxiv.org/abs/2308.03296>`_ (Grosse et al., 2023, Appendix B.1, Eq. 36). Rows without a label are zero.
* ``gradient`` scores row ``t`` by the per-token gradient at position ``t``. This is the paper's simpler tokenwise attribution (Eq. 31). Row ``t`` is position ``t``'s effect on the loss of every later token, since later tokens attend to it, so it isn't the influence of any one token.
* ``input`` scores row ``t`` by token ``t`` as an input: how much the per-example score drops when token ``t``'s embedding is set to zero. This is how the paper defines input token influence in the main text (Section 3.3).
* ``input_slope`` scores row ``t`` by how fast the per-example score changes as token ``t``'s embedding is scaled up, the paper's first-order estimate of input token influence (Appendix B.1, Eq. 38).

The paper estimates output token influence by moving the weights a small step along the query and comparing each token's loss before and after. Bergson computes the rate of change exactly instead, with one forward-mode pass (a Jacobian-vector product) per query column that covers every token in the batch, so aggregate the query when you can. Without ``attribute_tokens`` or ``data.span_column`` the setting has no effect: both give the same per-example scores, which the cheaper gradient path computes.

``output`` and the input modes need an unprojected query (``projection_dim: 0``) and dot-product scoring, and don't support ``loss_fn: kl``, ``optimizer_state``, ``split_attention_modules``, quantized models, FSDP, or fused MoE experts. The fused attention kernels don't implement forward-mode derivatives, so ``output`` and ``input_slope`` load the model with eager attention. The run saves ``data.hf`` with each example's loss, as the gradient path does, but not ``total_processed.pt``, which only Hessian fitting reads.

For a model too large for one GPU, ``score_cfg.device_map_auto`` splits its layers across every visible GPU in a single process, since FSDP can't run the forward-mode passes. Only one GPU computes at a time, so this makes the model fit without making it faster. The query is prepared on the first GPU before each block moves to its layer's GPU, so the first GPU must hold the whole query beside its share of the model. Offloading to the CPU or disk isn't supported. ``input_slope`` and ``input_window`` also need the layers after the last block, including the output layer, on the last block's GPU, which an output layer tied to the input embeddings isn't.

Input token influence
~~~~~~~~~~~~~~~~~~~~~

A prompt token has an input influence but no loss term, so the input modes can rank prompt tokens that ``output`` scores zero. Input rows don't sum to the per-example score, so they need ``attribute_tokens`` and don't support ``data.span_column``. A document's last token feeds no loss term, so its always-zero row is left out.

The input modes trade accuracy for cost. For a ``T``-token document and each query column:

* ``input_slope`` is the paper's first-order estimate: one forward-mode pass with a backward pass inside it, for a whole batch of documents.
* ``input`` is exact: about ``T / 2`` forward-mode passes over the document.
* ``input`` with ``score_cfg.input_window`` reruns only that many positions after each token and estimates the effect on the rest: about ``input_window`` forward-mode passes plus one backward pass, whatever the document's length. Its scores are usually close to ``input``'s.

``input`` gives the same scores as setting each token's embedding to zero in turn and scoring the document again. Zeroing a token leaves every earlier position unchanged, so Bergson reruns only the positions from each token on, many tokens to a pass; ``token_batch_size`` caps the positions in each pass. It supports models whose every layer is attention through transformers' attention functions (Llama, Qwen, OLMo, Phi-3, GPT-2 and most other recent decoders), but not hybrids with convolution or state-space layers, attention logit soft-capping, rotary embeddings that rescale with the document's length (LongRoPE), or documents longer than a sliding attention window.

With ``input_window``, how the rerun positions change each later position's attention is exact. Only the step from there to the loss is first-order: each layer's change in attention output goes to the loss separately, as if the later positions' queries hadn't changed. So a token's score is less accurate the more zeroing it moves the attention of the positions after its window. On documents of about 100 tokens with a window of 8, the window's scores had a rank correlation of 0.89 to 0.98 with ``input``'s on SmolLM2-135M and Qwen3-0.6B, but only 0.8 to 0.9 on Pythia-160m, where zeroing a token often moves a later position's attention almost entirely. Those figures are for double precision: Pythia's attention logits reach about 1e5, so its window scores in single precision are much less accurate, so score it with ``precision: fp64``. ``input`` in single precision matched double precision on it. Peak memory still grows with the square of the document's length.

Attention sinks are tokens, often the document's first, that most later positions attend to whatever the document says. Zeroing one moves much of the document's attention elsewhere, so ``input_window`` scores sinks unreliably: on small models, its score for the first token was often the document's highest, and off by up to 2.4 times the largest exact score. With any input mode, a sink's score mostly measures how the model handles losing the sink rather than what the token says, so leave sinks out of rankings or look at them separately.

``input_slope``'s backward pass reruns the model a transformer block at a time, so besides the logits it holds only one block's activations. It needs each block to take the previous block's output, so it doesn't support multimodal models or models that pass the embeddings to every block, such as Gemma 3n. Its rows are second derivatives, so rounding matters more than for the other modes; score in fp32 or wider.

Span attribution
----------------

A midpoint between attributing tokens and attributing documents is attributing contiguous spans of tokens within documents.

Attribute spans by pre-tokenizing your dataset, defining your desired spans over each row in a dataset column, and passing the name of the column to Bergson with ``data.span_column``. This column must hold each document's span start positions, which could mark a sentence, a paragraph or a fixed-width window. The starts must be increasing and begin at 0, so the spans partition the document:

.. code-block:: yaml

   steps:
     - score:
         index_cfg:
           data:
             dataset: my_pretokenized_dataset
             span_column: span_starts     # e.g. [0, 46, 91, ...] per document
         score_cfg:
           query_path: runs/ekfac/kfac_query

The column must be generated outside Bergson. You can generate fixed windows with a ``map``:

.. code-block:: python

   ds = ds.map(lambda row: {"span_starts": list(range(0, len(row["input_ids"]), 64))})

The cost of span attribution is the same as token attribution when ``score_cfg.token_influence`` is ``output``, and between per-token and per-document attribution when ``score_cfg.token_influence`` is ``gradient``. Unevenly chunked spans cost a little more than even ones because each batch of spans is padded. A span's attribution score is the sum of its per-token scores.

Low-rank query gradients
------------------------

To fit a large batch of unprojected queries into GPU memory when attributing using an influence function with a factored Hessian (like EKFAC), set ``score_cfg.query_rank`` to truncate each module's preconditioned query gradient via SVD:

.. code-block:: yaml

   steps:
     - influence:
         hessian_cfg: {method: kfac, ev_correction: true}
         score_cfg: {query_rank: 32}

This shrinks each module's query from ``out * in`` to ``(out + in) * query_rank`` entries on GPU. Rank 32 is usually sufficient. Set ``score_cfg.query_full_svd: true`` to use an exact SVD instead of the default randomized one.

Projected gradients are unsupported. Forward-mode token scoring reconstructs one query direction at a time from the factors.

Saving low-rank queries during collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For large query sets, enable ``hessian_pipeline_cfg.save_low_rank_queries`` to avoid writing a dense query index. Bergson fits the Hessian first. During query backpropagation it applies the inverse Hessian and computes an SVD for each query and module, then saves the factors at the scoring precision. Modules whose smaller dimension is at most the requested rank stay dense.

This example fits EKFAC on 30,000 training documents and scores every training document against each query.

.. code-block:: yaml

   steps:
     - influence:
         index_cfg:
           run_path: runs/example
           model: EleutherAI/pythia-14m
           data: {dataset: train}
         hessian_cfg: {method: kfac, ev_correction: true, use_dataset_labels: true}
         hessian_pipeline_cfg:
           query: {dataset: queries, aggregation: none}
           stats_sample_size: 30000
           save_low_rank_queries: true
         preprocess_cfg: {}
         score_cfg: {query_rank: 32, precision: bf16}

For ``influence``, ``stats_sample_size`` defaults to 100,000. If the dataset exceeds the limit, both fit passes use the first N documents after the same seed-0 shuffle, before allocating batches to workers. Scoring preserves the full dataset and its order. Use ``stats_sample_size: null`` in YAML or ``--stats_sample_size 0`` on the command line for an uncapped fit.

Use individual queries from a dataset with no projection, contrast, ASTRA or factored Tikhonov damping. The saved ``kfac_query`` directory can be reused as ``score_cfg.query_path`` without loading the Hessian or repeating the SVD. Rebuild the query factors when changing the fit, damping or rank. Use ``score_cfg.query_batch_size`` to limit how many queries each scoring pass loads onto each GPU.

Method details
--------------

Gradient autocorrelation
~~~~~~~~~~~~~~~~~~~~~~~~

The simplest preconditioner: for each module, the per-module second moments :math:`H = \sum_n g_n^\top g_n` of the per-example training gradients. It is the primary preconditioner for compressed gradients, including TrackStar's per-module Grams and TRAK's joint Gram over the whole projected gradient. See :doc:`gradient-stores` and :doc:`trak`.

KFAC
~~~~

KFAC is a simple influence function with moderate accuracy and a fairly low computational cost.

KFAC's :math:`H` is a damped Kronecker-factored approximation to the Gauss-Newton Hessian. The :math:`H` is fitted on the training set with the fully trained model, so KFAC does not require access to training checkpoints or any other training artifacts.

EKFAC
~~~~~

EKFAC is the workhorse of influence functions, providing fairly good accuracy and a fairly low computational cost.

EKFAC's :math:`H` is a damped Kronecker-factored approximation to the Gauss-Newton Hessian. The :math:`H` is fitted on the training set with the fully trained model, so EKFAC does not require access to training checkpoints or any other training artifacts. Compared to KFAC, EKFAC's :math:`H` applies an additional correction step, where the Kronecker product's eigenvalues are set to the second moments of the gradients in the Kronecker eigenbasis.

TKFAC
~~~~~

KFAC with each batch's activation covariance weighted by the trace of that batch's gradient covariance, and vice versa, so the Kronecker product keeps the trace of the block it approximates.

Shampoo
~~~~~~~

A Kronecker-factored :math:`H` built from the batch parameter gradients :math:`\nabla W = G^\top X` rather than from activations and output gradients separately: the left factor sums :math:`\nabla W \nabla W^\top` over batches and the right factor sums :math:`\nabla W^\top \nabla W`, divided by its trace. These are the preconditioner factors of the Shampoo optimizer.

Optimizer state
~~~~~~~~~~~~~~~

These states can be loaded from Adam training buffers, i.e. the ``optimizer.pt`` generated by the Hugging Face Trainer or its ``hf://`` URI. Each gradient element is divided by the square root of the training optimizer's second-moment estimate, which is the per-parameter scaling the optimizer applied to the same gradients during training. The same ``--optimizer_state`` must be given for the index and the query gradients. See :doc:`../preprocessing`.

LiSSA Solver
~~~~~~~~~~~~

``bergson lissa`` estimates each query's :math:`(G + \lambda I)^{-1} g_q`, where :math:`G` is the Gauss-Newton Hessian approximation of the training loss, with the `LiSSA <https://arxiv.org/abs/1602.03943>`_ iterative solver's truncated series :math:`\sigma^{-1} \sum_t (I - (G + \lambda I) / \sigma)^t g_q`, each term estimating :math:`G` on a random batch of training documents, averaged over repeats.

This is the influence estimator of `Bae et al. <https://arxiv.org/abs/2209.05364>`_.

The series converges when the scale :math:`\sigma` exceeds half the largest eigenvalue of :math:`G + \lambda I`. Each term costs about five forward passes over the batch, per query. See ``examples/gpt2_wikitext_leaderboard/lissa.yaml``.
