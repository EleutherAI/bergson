Bergson Documentation
=====================

Bergson is a library for gradient-based data attribution of transformers. Data attribution methods estimate the effect on a behavior of interest of removing data points from a model's training corpus, and enable data filtering, re-weighting, and interpretability. There are several common workflows in data attribution of LLM behaviors that suit different data attribution methods:

* For a model debugging loop over a pretraining dataset, we may want to perform many efficient serial attributions. We can achieve this using a reusable compressed gradient index (see P-SIFT, TrackStar), optionally followed by a step that re-ranks top-scoring documents using a less efficient and more powerful method (see EKFAC-ASTRA-SOURCE and friends).
* To investigate properties of generalization in tiny models like GPT-2, we may want a highly accurate attribution. We can achieve this using a near-optimal and more computationally expensive method like MAGIC.
* For medium scale experiments, such as when debugging LLM post-training pipelines, a medium efficiency, medium accuracy method like EKFAC may be appropriate. 
* For analyses covering multiple training stages, MAGIC and SOURCE are principled options.

We provide options for analyzing models and datasets at all these scales and levels of granularity:

* Compressed or uncompressed gradients.
* Per-token, per-span, and per-sequence attribution.
* On-disk gradient stores for on-the-fly queries.
* Support for HuggingFace Transformers models and Datasets, including on-disk datasets in a variety of formats.
* Query aggregation following `LESS <https://arxiv.org/pdf/2402.04333>`_ and other strategies.
* On-GPU gradient store queries, or sharded FAISS indexes for fast queries at scale.
* Gradient collection during or after training.
* Parallelized operations across multiple GPUs or nodes.
* Loading gradient indexes with or without their module-wise structure.
* Attention module gradients split by head.
* Support for Mixture-of-Experts models.

Installation
------------

.. code-block:: bash

   pip install bergson

Quickstart
-----------

Build an index of gradients:

.. code-block:: bash

   bergson build runs/quickstart --model EleutherAI/pythia-14m --dataset NeelNanda/pile-10k --truncation

Load the gradients:

.. code-block:: python

   from pathlib import Path
   from bergson import load_gradients

   gradients = load_gradients(Path("runs/quickstart"))

.. toctree::
   :maxdepth: 2
   :caption: Methods

   methods/influence-functions
   methods/gradient-stores
   methods/trak
   methods/magic
   methods/approximate_unrolling

.. toctree::
   :maxdepth: 2
   :caption: Pipeline & Tools

   building_blocks
   data-preprocessing
   gradient-collection
   preprocessing
   training
   evaluation
   numerical-stability
   reproducibility
   performance

.. toctree::
   :maxdepth: 2
   :caption: Reference

   leaderboard
   cli
   api
   benchmarks/index
   limitations

.. toctree::
   :maxdepth: 2
   :caption: Experiments

   experiments

Content Index
-------------

* :ref:`genindex`

If you have suggestions, questions, or would like to collaborate, please email lucia@eleuther.ai or drop us a line in the #data-attribution channel of the EleutherAI Discord!
