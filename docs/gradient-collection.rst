Gradient Collection
===================

Most gradient collection for attribution happens on a single model checkpoint. For this use ``bergson build``:

.. code-block:: bash

   bergson build <output_path> --model <model_name> --dataset <dataset_name>

This will create a directory at ``<output_path>`` containing the gradients for each training sample in the specified dataset. The ``--model`` and ``--dataset`` arguments should be compatible with the Hugging Face ``transformers`` library. ``--dataset`` accepts a Hugging Face Hub dataset ID, a local ``.csv`` or ``.json``/``.jsonl`` file, or a directory produced by ``Dataset.save_to_disk``. By default it assumes that the dataset has a ``text`` column, but you can specify other columns using ``--prompt_column`` and optionally ``--completion_column``. See :doc:`data-preprocessing` for the full set of column options. The ``--help`` flag will show you all available options.

You can also use the library programmatically to build an index. The ``collect_gradients`` function is just a bit lower level than the CLI tool, and allows you to specify the model and dataset directly as arguments. The result is a HuggingFace dataset which contains a handful of new columns, including ``gradients``, which contains the gradients for each training sample. You can then use this dataset to compute attributions.

At the lowest level of abstraction, the ``GradientCollector`` context manager allows you to efficiently collect gradients for *each individual example* in a batch during a backward pass, simultaneously randomly projecting the gradients to a lower-dimensional space to save memory. If you use Adafactor normalization we will do this in a very compute-efficient way which avoids computing the full gradient for each example before projecting it to the lower dimension. There are three main ways to consume the collected gradients:

1. With a ``builder``, which streams each batch of per-example gradients to an on-disk index. This is what ``bergson build`` uses.
2. With a ``scorer``, which scores each per-example gradient against precomputed query gradients on the fly and discards it. This is what ``bergson score`` uses.
3. With ``skip_index=True``, which accumulates gradients in the collector's ``mod_grads`` dictionary (keyed by module name) for direct inspection. This is the simplest and most flexible approach but is more memory-intensive.

To instead consume each module's gradients mid-backward — e.g. for per-example summary statistics, without holding a full batch of gradients — subclass ``GradientCollector`` and override ``backward_hook``, then run your forward/backward inside the collector's context manager:

.. code-block:: python

   @dataclass(kw_only=True)
   class SummaryStatsCollector(GradientCollector):
       stats: dict = field(default_factory=dict)

       @HookCollectorBase.split_attention_heads  # keep attention_cfgs working
       def backward_hook(self, module, g):
           P = self._compute_gradient(module, g)  # normalized + projected, [N, ...]
           self.stats.setdefault(module._name, []).append(P.flatten(1).norm(dim=1).cpu())

Score a Dataset
---------------

You can score a dataset against an existing query index that is held in memory without saving its gradients to disk. Score each query index item individually, or aggregate the query index items into one using ``--aggregation mean`` or ``--aggregation sum``:

.. code-block:: bash

   bergson score <output_path> --model <model_name> --dataset <dataset_name> --query_path <existing_index_path> --score individual --aggregation mean

You can also aggregate your query dataset into a single mean or sum gradient as it's built:

.. code-block:: bash

   bergson build <output_path> --model <model_name> --dataset <dataset_name> --aggregation mean --unit_normalize --hessian_path <path_to_hessian>

Query an On-Disk Gradient Index
-------------------------------

We provide a query Attributor which supports unit normalized gradients and KNN search out of the box. Access it via CLI with

.. code-block:: bash

   bergson query --index <index_path> --model <model_name> --unit_norm

or programmatically with

.. code-block:: python

   from bergson import Attributor, FaissConfig

   attr = Attributor(args.index, device="cuda")

   ...
   query_tokens = tokenizer(query, return_tensors="pt").to("cuda:0")["input_ids"]

   # Query the index
   with attr.trace(model.base_model, 5) as result:
       model(query_tokens, labels=query_tokens).loss.backward()
       model.zero_grad()

To efficiently query on-disk indexes, perform ANN searches, and explore many other scalability features add a FAISS config:

.. code-block:: python

   attr = Attributor(args.index, device="cuda", faiss_cfg=FaissConfig("IVF1,SQfp16", mmap_index=True))

   with attr.trace(model.base_model, 5) as result:
       model(query_tokens, labels=query_tokens).loss.backward()
       model.zero_grad()

Collect Raw Training Gradients
------------------------------

For experiments using raw training gradients, use the HF Trainer callback (``GradientCollectorCallback``). Gradient collection during training is supported via an integration with HuggingFace's Trainer and SFTTrainer classes. Training gradients are saved in the original order corresponding to their dataset items, and when the ``track_order`` flag is set the training steps associated with each training item are separately saved.

.. code-block:: python

   from bergson.huggingface import GradientCollectorCallback, prepare_for_gradient_collection

   callback = GradientCollectorCallback(
       path="runs/example",
       track_order=True,
   )
   trainer = Trainer(
       model=model,
       args=training_args,
       train_dataset=dataset,
       eval_dataset=dataset,
       callbacks=[callback],
   )
   trainer = prepare_for_gradient_collection(trainer)
   trainer.train()

Collect Individual Attention Head Gradients
-------------------------------------------

By default Bergson collects gradients for named parameter matrices, but per-attention head gradients may be collected by configuring an ``AttentionConfig`` for each module of interest.

.. code-block:: python

   from bergson import AttentionConfig, IndexConfig, collect_gradients
   from transformers import AutoModelForCausalLM

   model = AutoModelForCausalLM.from_pretrained("RonenEldan/TinyStories-1M", trust_remote_code=True, use_safetensors=True)

   collect_gradients(
       model=model,
       data=data,
       processor=processor,
       cfg=IndexConfig(run_path="runs/split_attention"),
       attention_cfgs={
           # Head configuration for the TinyStories-1M transformer
           "h.0.attn.attention.out_proj": AttentionConfig(num_heads=16, head_size=4, head_dim=2),
       },
   )

Collect GRPO Loss Gradients
---------------------------

For RL rollouts, include advantages for a Dr. GRPO policy gradient, e.g. as logged by a GRPO trainer, as a dataset column and specify the column name with ``--advantage_column``:

.. code-block:: bash

   bergson build <output_path> --model <model_name> --dataset <dataset_name> --advantage_column <advantage_column_name>

Mixture-of-Experts Models
-------------------------

We support gradient collection for models with fused MoE modules, which don't use ``nn.Linear``, and models where each expert is its own module in an ``nn.ModuleList`` that's called in an ``moe()`` method.

To collect gradients for fused MoE modules, specify the fused modules' hookpoints, which are listed in ``model.named_modules()``, as a comma-separated list of globs:

.. code-block:: bash

   bergson build <output_path> --model openai/gpt-oss-20b --dataset <dataset_name> \
       --moe_experts "model.layers.*.mlp.experts"

On-disk indices will then save expert gradients under full module names defined with respect to the base model, e.g. ``layers.0.mlp.experts.expert_3.gate_up_proj``.

See ``examples/tiny_method_demonstrations/moe_experts.yaml`` for an example that includes excluding specific experts using ``filter_modules``.

For programmatic usage, call ``bergson.expand_moe(model, "model.layers.*.mlp.experts")`` before building the Trainer.

Expert gradient collection currently has several limitations. ``attribute_tokens`` is rejected because an expert's gradient rows are the tokens routed to it and do not line up with token positions. Span attribution with ``data.span_column`` is supported with ``score_cfg.token_influence: gradient`` mode attribution, where an expert's span gradient sums the span's tokens that were routed to it. The router is untracked, being a 2D parameter rather than a module. And enabling MoE gradient collection currently disables a grouped-matmul kernel, which reduces performance somewhat. K-FAC and EK-FAC fits instead run a layer's experts in batches, unless they are ``nn.ModuleList`` experts that compute something other than ``down_proj(act_fn(up_proj(x)))``.
