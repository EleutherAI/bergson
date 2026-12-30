Performance
===========

Multi-GPU runs
--------------

If `nvidia-smi topo -m` shows SYS between GPUs, setting NCCL_P2P_LEVEL=SYS might speed up multi-GPU Bergson runs.

Fitting Hessian approximations
------------------------------

Hessian fitting can be batched over modules as well as documents. Set ``hessian_cfg.module_partitions`` to fit the factors in that many groups of modules, one pass over the data per group, when they don't all fit in memory at once.

CPU memory
----------

Under FSDP every rank reads only its own slice of a safetensors checkpoint, straight to its device. A rank loads the whole model on the CPU before sharding it when the checkpoint can't be read a slice at a time: it is quantized, has no safetensors files, is a saved adapter, is loaded at a ``revision``, or stores a parameter in pieces that transformers combines in some way other than stacking (e.g. Mixtral's experts). ``astra.factors_on_cpu`` keeps the query and the solver's momentum on each rank and the Kronecker factors of a share of the modules. With whole-model loading the host memory used is roughly ranks × (model + two gradient-sized vectors) + factors; with sliced loading the model term goes away. PyTorch builds that use mimalloc for CPU allocations (e.g. CUDA 2.15) keep freed CPU memory committed, so the model stays in CPU after sharding. Set ``export MIMALLOC_PURGE_DELAY=0`` to free this memory immediately.

On some nodes (e.g. GH200) each GPU's memory is also a NUMA node of the host. Once the CPUs' memory is full, the kernel places host pages in GPU memory, so CUDA can run out of memory while PyTorch reports far less allocated than the device holds. ``numastat -p <pid>`` shows host pages on the GPU nodes. Use ``numactl --membind=<CPU nodes> python -m bergson ...`` to keep them off.
