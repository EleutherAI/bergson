Performance
===========

Multi-GPU runs
--------------

If `nvidia-smi topo -m` shows SYS between GPUs, setting NCCL_P2P_LEVEL=SYS might speed up multi-GPU Bergson runs.

Set ``bergson.score.scorer.MAX_DIRECT_LOW_RANK_BATCH_SIZE`` in each worker to the largest local batch size for scoring dense gradients directly against low-rank query factors (default ``1``, ``0`` disables this optimization).

Fitting Hessian approximations
------------------------------

Hessian fitting can be batched over modules as well as documents. Set ``hessian_cfg.module_partitions`` to fit the factors in that many groups of modules, one pass over the data per group, when they don't all fit in memory at once.

To fit more tokens per batch, raise ``--token_batch_size`` and use ``--max_batch_size`` to cap the number of documents per worker.
For distributed KFAC and EKFAC fits, ``--max_gather_bytes`` sets a target for each dense receive buffer across all workers.
For example, ``--max_gather_bytes 1073741824`` targets 1 GiB. The default (``0``) leaves gathers unsplit.

Chunking trades extra transfers for smaller temporary buffers. Each transfer must hold at least one row or one document gradient per worker.
The model still sees complete documents. The target excludes model activations, stored factors, cached rotations and routed expert exchanges.

Scoring
-------

To fit more unprojected queries in GPU memory when attributing using an influence function with a factored Hessian, set ``score_cfg.query_rank`` (see :ref:`methods/influence-functions:Low-rank query gradients`), or set ``score_cfg.query_batch_size`` to score queries in batches over multiple passes.

CPU memory
----------

``astra.factors_on_cpu`` keeps the query and the solver's momentum on each rank and the Kronecker factors of a share of the modules, so the host memory used is roughly ranks × two gradient-sized vectors + factors.

Under FSDP with a checkpoint that can't be read a slice at a time (e.g. a quantized one or a saved adapter), every rank loads the whole model on the CPU before sharding it. PyTorch builds that use mimalloc for CPU allocations (e.g. CUDA 2.15) keep that memory committed. Set ``export MIMALLOC_PURGE_DELAY=0`` to free it immediately.

On some nodes (e.g. GH200) each GPU's memory is also a NUMA node of the host. Once the CPUs' memory is full, the kernel places host pages in GPU memory, so CUDA can run out of memory while PyTorch reports far less allocated than the device holds. ``numastat -p <pid>`` shows host pages on the GPU nodes. Use ``numactl --membind=<CPU nodes> python -m bergson ...`` to keep them off.
