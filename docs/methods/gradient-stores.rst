Gradient Stores
===============

Gradient stores save compressed per-example gradients on disk for reuse across queries, e.g. as the retrieval stage of a two-stage pipeline as proposed in `Efficient Retrieval of Influential LLM Training Examples <https://simons.berkeley.edu/talks/roger-grosse-university-toronto-2026-04-13>`_ (see :ref:`build <build-command>` and :ref:`Rerank Candidates <methods/influence-functions:Rerank Candidates>`).

Compress Gradients
------------------

``index_cfg.projection_dim`` randomly down-projects the gradients before they are scored, compressing each module's gradient to its own ``[projection_dim, projection_dim]`` block:

.. code-block:: yaml

   steps:
     - influence:
         index_cfg:
           projection_dim: 64
         hessian_cfg: {method: kfac}

The Kronecker factors are projected with the same matrices as the gradients, and the inverse of :math:`(P_l G P_l^\top) \otimes (P_r A P_r^\top)` is applied to the projected query, where :math:`G` and :math:`A` are the gradient and activation factors. The damping is relative to the mean eigenvalue of the projected factors.

With ``projection_target: global`` each module's gradient is projected and the results are summed into one ``[projection_dim]`` vector. ``projection_type: hadamard`` projects each module with a subsampled randomized Hadamard transform (SRHT): random signs, a fast Walsh-Hadamard transform and ``projection_dim`` sampled entries, so no projection matrix is formed.

P-SIFT
------

P-SIFT applies :math:`H^{-1/2}` to both the training and query gradients before projecting them into one vector, and scores them by their dot product. It works with factored preconditioners (KFAC, EKFAC, TKFAC, and Shampoo), enabled in ``influence`` with ``hessian_pipeline_cfg.precondition_index`` and ``projection_target: global``:

.. code-block:: yaml

   steps:
     - influence:
         index_cfg:
           projection_dim: 131072
           projection_type: hadamard
           projection_target: global
         hessian_cfg: {method: kfac, ev_correction: true}
         hessian_pipeline_cfg: {precondition_index: true}

The projected scores are unbiased, with an error of about :math:`\sqrt{E(z,z) E(q,q) / \text{projection\_dim}}` for an influence :math:`E(z,q) = g_z^\top H^{-1} g_q`. Without ``precondition_index`` the inverse is applied to the query only, and the error scales with :math:`\|g_z\| \|H^{-1} g_q\|` instead.

EKFAC (``ev_correction``) supports only ``precondition_index``.

To build a reusable on-disk store instead of scoring on the fly, fit the factors with ``bergson hessian`` and pass ``--hessian_path`` (and ``--ev_correction`` for EKFAC) to ``bergson build`` with ``--projection_dim``, ``--projection_target global``, and ``--projection_type hadamard``. Add ``--store_signs`` to store one bit per projected entry, which fits a 32 times larger ``--projection_dim`` in the same space; search that index with ``Attributor``, as in ``examples/gpt2_wikitext_leaderboard/ekfac_psift_signs.yaml``. See ``examples/gpt2_wikitext_leaderboard/ekfac_psift.yaml`` and ``examples/gpt2_wikitext_leaderboard/kfac_psift.yaml``.

TrackStar
---------

``trackstar`` is a high-level pipeline for the TrackStar influence method. The pipeline computes and mixes hessian preconditioners, then scores queries on the fly, following the methodology described in
`Scalable Influence and Fact Tracing for Large Language Model Pretraining <https://arxiv.org/abs/2410.17413>`_
(Chang et al., 2024). The TrackStar method is designed for use in large-scale language model attribution, so it's fast and efficient.

The TrackStar CLI scores items on-the-fly. To build a reusable index that can be used for multiple serial TrackStar queries, build the TrackStar index and Hessian first, then query the index. See ``examples/pretraining_scale_attribution`` for an example where an on-disk TrackStar index is built in one step in ``build.yaml``, then queried as part of a two-stage retrieval pipeline in ``query_and_rerank.yaml``.

What It Produces
~~~~~~~~~~~~~~~~

A directory at ``run_path`` with the following subdirectories:

- ``value_hessian/`` — hessian fitted on the value (training) dataset.
- ``query_hessian/`` — hessian fitted on the query dataset.
- ``mixed_hessian/`` — mixed hessian combining value and query statistics.
  Contains ``config.yaml``, ``normalizers.pth``, ``hessians.pth``,
  ``hessians_eigen.pth``, and ``processor_config.yaml``.
- ``query/`` — gradient index built on the query dataset (same artifacts as ``build``).
- ``scores/`` — scores for the value dataset (same artifacts as ``score``).

Key Options
~~~~~~~~~~~

- ``--data.dataset``: the value (training) dataset.
- ``--query.dataset``: the query dataset.
- ``--contrast.dataset``: a control dataset whose aggregated gradient is
  subtracted from the query's, so scores measure the difference between the query
  loss and the control loss.
- ``--target_downweight_components``: number of gradient components to downweight when
  mixing hessians (default 1000).

Example
~~~~~~~

.. code-block:: bash

   bergson trackstar runs/my-trackstar \
       --model EleutherAI/pythia-14m \
       --data.dataset NeelNanda/pile-10k \
       --data.truncation \
       --query.dataset NeelNanda/pile-10k \
       --query.truncation \
       --projection_dim 16

See :doc:`../cli` for the full ``TrackstarConfig`` API reference.
