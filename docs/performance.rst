Performance
===========

Multi-GPU runs
--------------

If `nvidia-smi topo -m` shows SYS between GPUs, setting NCCL_P2P_LEVEL=SYS might speed up multi-GPU Bergson runs.

Set ``bergson.score.scorer.MAX_DIRECT_LOW_RANK_BATCH_SIZE`` in each worker to the largest local batch size for scoring dense gradients directly against low-rank query factors (default ``1``, ``0`` disables this optimization).

For a model too large for one GPU, ``--device_map_auto`` (``index_cfg.distributed.device_map_auto``) splits its layers across every visible GPU in a single process, for building an index, fitting a Hessian and scoring. While fitting a Hessian, each module's factors stay on its layer's GPU, so only activations cross between GPUs, at layer boundaries. Applying the fitted Hessian to the query or the index still holds every module's factors on the first GPU. Only one GPU computes at a time, so this makes the model fit without making it faster. FSDP instead gathers every layer's weights on every GPU for each batch, which is slow on GPUs without fast links between them, and can't run forward-mode token influence. ASTRA, LiSSA and training don't support ``device_map_auto``; ASTRA has ``astra.gpus_per_process``. Offloading to the CPU or disk isn't supported.

Fitting Hessian approximations
------------------------------

Hessian fitting can be batched over modules as well as documents. Set ``hessian_cfg.module_partitions`` to fit the factors in that many groups of modules, one pass over the data per group, when they don't all fit in memory at once.

Scoring
-------

To fit more unprojected queries in GPU memory when attributing using an influence function with a factored Hessian, set ``score_cfg.query_rank`` (see :ref:`methods/influence-functions:Low-rank query gradients`), or set ``score_cfg.query_batch_size`` to score queries in batches over multiple passes.

When saving low-rank queries, Bergson batches randomized SVD across up to eight routed experts. Set ``bergson.collector.low_rank.MAX_EXPERT_SVD_ELEMENTS`` per worker to limit the number of solved FP32 gradient elements in each group (default ``2**25``, or 128 MiB). Set it to ``0`` to process one expert at a time.

CPU memory
----------

``astra.factors_on_cpu`` keeps the query and the solver's momentum on each rank and the Kronecker factors of a share of the modules, so the host memory used is roughly ranks × two gradient-sized vectors + factors.

Under FSDP with a checkpoint that can't be read a slice at a time (e.g. a quantized one or a saved adapter), every rank loads the whole model on the CPU before sharding it. PyTorch builds that use mimalloc for CPU allocations (e.g. CUDA 2.15) keep that memory committed. Set ``export MIMALLOC_PURGE_DELAY=0`` to free it immediately.

On some nodes (e.g. GH200) each GPU's memory is also a NUMA node of the host. Once the CPUs' memory is full, the kernel places host pages in GPU memory, so CUDA can run out of memory while PyTorch reports far less allocated than the device holds. ``numastat -p <pid>`` shows host pages on the GPU nodes. Use ``numactl --membind=<CPU nodes> python -m bergson ...`` to keep them off.
