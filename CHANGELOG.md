# CHANGELOG


## v2.23.0 (2027-01-02)

### Features

- Split the model across GPUs for every forward-mode token influence
  ([`d193e4d`](https://github.com/EleutherAI/bergson/commit/d193e4d3a68a4a2737a1304912436aa43430c21c))

- Split the model across GPUs for every step
  ([`1799b0a`](https://github.com/EleutherAI/bergson/commit/1799b0a582a3a5c2353f23b459cd3ca78c7dd4bf))


## v2.22.1 (2027-01-02)

### Performance Improvements

- Compute token influence logits only at labeled positions, in chunks
  ([`783a8dc`](https://github.com/EleutherAI/bergson/commit/783a8dcee80a63152c31574695b0a8e20b598f10))


## v2.22.0 (2027-01-01)

### Features

- Split the model across GPUs for output token influence
  ([`a1b1bc4`](https://github.com/EleutherAI/bergson/commit/a1b1bc4f9ecb96c5102429f08cabbd6d97e415b8))

### Performance Improvements

- Add each module's gradients to an aggregated index as they arrive
  ([`b5761e4`](https://github.com/EleutherAI/bergson/commit/b5761e47b56aab310dc92b400473ba02da9ad822))


## v2.21.3 (2027-01-01)

### Performance Improvements

- Run input_slope's backward pass a transformer block at a time
  ([`ec96e26`](https://github.com/EleutherAI/bergson/commit/ec96e265de1bf984afa930725eb38faaf3d6f487))


## v2.21.2 (2027-01-01)

### Bug Fixes

- Normalize input_window's attention by each row's largest logit
  ([`23e535f`](https://github.com/EleutherAI/bergson/commit/23e535f83a5624ad1661de306902bc5cacf8a961))

- Sum the attention outside input_window's window in logarithms
  ([`789f54d`](https://github.com/EleutherAI/bergson/commit/789f54dd9b7a76559405394fbe64728a46ce1457))


## v2.21.1 (2027-01-01)

### Bug Fixes

- Collect the latent projections of transformers' built-in Nemotron-H
  ([#692](https://github.com/EleutherAI/bergson/pull/692),
  [`9122ffe`](https://github.com/EleutherAI/bergson/commit/9122ffed89465c8e615ec2ac53a54b4a30578749))

### Performance Improvements

- Avoid dense causal masks ([#690](https://github.com/EleutherAI/bergson/pull/690),
  [`be66c92`](https://github.com/EleutherAI/bergson/commit/be66c92df0e34be892f123a35680b87d4b1a430f))


## v2.21.0 (2026-12-31)

### Features

- Save low-rank influence queries during backward and limit fit documents
  ([#687](https://github.com/EleutherAI/bergson/pull/687),
  [`82674f7`](https://github.com/EleutherAI/bergson/commit/82674f78181fb905f9e793084c869fdc7fb41550))

### Performance Improvements

- Keep MoE experts in the checkpoint's dtype in FSDP Hessian fits
  ([#677](https://github.com/EleutherAI/bergson/pull/677),
  [`879afa0`](https://github.com/EleutherAI/bergson/commit/879afa0faa44b8aa1325427b880f1d4587503884))


## v2.20.0 (2026-12-31)

### Features

- SVD queries and new token modes for SOURCE
  ([#684](https://github.com/EleutherAI/bergson/pull/684),
  [`a06ebed`](https://github.com/EleutherAI/bergson/commit/a06ebed8141bb30b54bd2e461632275a7b3d495e))


## v2.19.2 (2026-12-31)

### Performance Improvements

- Score very long rollouts directly against low-rank queries
  ([#686](https://github.com/EleutherAI/bergson/pull/686),
  [`b056624`](https://github.com/EleutherAI/bergson/commit/b0566247c2e3f4f199773fa3d2b9f93cb50d77e0))


## v2.19.1 (2026-12-31)

### Documentation

- Add gradient stores page ([#682](https://github.com/EleutherAI/bergson/pull/682),
  [`c0e41c2`](https://github.com/EleutherAI/bergson/commit/c0e41c2c752fb71fcc5b63d263f0ed5c716fc1b3))

- Document low-rank SVD query gradients ([#685](https://github.com/EleutherAI/bergson/pull/685),
  [`e6c475a`](https://github.com/EleutherAI/bergson/commit/e6c475a14b6de8ab958ea5bb24748d57d2d5e9d6))

### Performance Improvements

- Multiply fused MoE experts with torch._grouped_mm
  ([#671](https://github.com/EleutherAI/bergson/pull/671),
  [`f982d4c`](https://github.com/EleutherAI/bergson/commit/f982d4c0244aa767f08850a8fe36583fd2141893))


## v2.19.0 (2026-12-31)

### Features

- SVD ([#673](https://github.com/EleutherAI/bergson/pull/673),
  [`dc94484`](https://github.com/EleutherAI/bergson/commit/dc94484418d1f38569f142d553208c8a8a711419))


## v2.18.1 (2026-12-31)

### Performance Improvements

- Eigendecompose both sides' covariances before ranks exchange eigenvectors
  ([#676](https://github.com/EleutherAI/bergson/pull/676),
  [`26518d6`](https://github.com/EleutherAI/bergson/commit/26518d661024b8d71f80e32433207ef4bb28e2d2))

- Precondition P-SIFT indexes up to 3x faster on MoE experts
  ([#681](https://github.com/EleutherAI/bergson/pull/681),
  [`18e7eca`](https://github.com/EleutherAI/bergson/commit/18e7eca90b50a2d57ff8706155b19dd0a0c8550e))

### Testing

- Make the suite faster on GPUs ([#675](https://github.com/EleutherAI/bergson/pull/675),
  [`271c79b`](https://github.com/EleutherAI/bergson/commit/271c79b03243126e3f3141eb200f3b909e2f1943))


## v2.18.0 (2026-12-30)

### Features

- Adam support for ASTRA-SOURCE ([#672](https://github.com/EleutherAI/bergson/pull/672),
  [`11559bb`](https://github.com/EleutherAI/bergson/commit/11559bbaf101515d4a8b955403dfa362fb454fae))


## v2.17.0 (2026-12-30)

### Bug Fixes

- Load stored buffers under FSDP ([#668](https://github.com/EleutherAI/bergson/pull/668),
  [`7ab126b`](https://github.com/EleutherAI/bergson/commit/7ab126bab837a41d9107ca725601e8aa54d81046))

### Features

- ASTRA-SOURCE ([#606](https://github.com/EleutherAI/bergson/pull/606),
  [`957fd7f`](https://github.com/EleutherAI/bergson/commit/957fd7f19acdceb30b43420e332a5a93e262078b))

### Performance Improvements

- Run MoE experts in batches when building and scoring gradients
  ([#669](https://github.com/EleutherAI/bergson/pull/669),
  [`11d1e93`](https://github.com/EleutherAI/bergson/commit/11d1e93237dca97ce2256651060a411c3547f119))


## v2.16.2 (2026-12-30)

### Bug Fixes

- Put models built empty under FSDP in evaluation mode
  ([#667](https://github.com/EleutherAI/bergson/pull/667),
  [`1a7fb6b`](https://github.com/EleutherAI/bergson/commit/1a7fb6b2c55bbe519c53d039f3fb4eb1e37dddca))

### Documentation

- Host benchmark plots on Hugging Face ([#666](https://github.com/EleutherAI/bergson/pull/666),
  [`f137497`](https://github.com/EleutherAI/bergson/commit/f137497f01052551ce35fcf3264f3418d66335de))


## v2.16.1 (2026-12-30)

### Bug Fixes

- Build the checkpoint's own model code when loading slices with trust_remote_code
  ([#665](https://github.com/EleutherAI/bergson/pull/665),
  [`0310b76`](https://github.com/EleutherAI/bergson/commit/0310b76bde96259ab3fa23a11a30dd98303daf02))

### Performance Improvements

- Have each FSDP rank read only its slice of the checkpoint
  ([#664](https://github.com/EleutherAI/bergson/pull/664),
  [`a9462af`](https://github.com/EleutherAI/bergson/commit/a9462af3ed0c9a87cd8937ac728039f900b5fd81))

- Rotate rows or document gradients, whichever is cheaper, in the EK-FAC correction pass
  ([#663](https://github.com/EleutherAI/bergson/pull/663),
  [`ddaf10d`](https://github.com/EleutherAI/bergson/commit/ddaf10d036aff2e6c70b9983a452f9e6647c617e))


## v2.16.0 (2026-12-30)

### Bug Fixes

- Start a new LoRA adapter from the same weights with and without FSDP
  ([#658](https://github.com/EleutherAI/bergson/pull/658),
  [`1cb2337`](https://github.com/EleutherAI/bergson/commit/1cb2337315dd5c8be0162ba78dec2ac24b7d713d))

### Features

- Optional gradient checkpointing in Hessian fits and gradient collection
  ([#656](https://github.com/EleutherAI/bergson/pull/656),
  [`5b479f9`](https://github.com/EleutherAI/bergson/commit/5b479f9c5a8323201e19f1f2a3df692e069273dc))

### Performance Improvements

- Compute the loss only at labeled positions, in chunks
  ([#655](https://github.com/EleutherAI/bergson/pull/655),
  [`cd1441e`](https://github.com/EleutherAI/bergson/commit/cd1441ed3af12bc5fc45097371c492bc44a84e87))

- Stop the backward pass at the first module a collector gathers
  ([#662](https://github.com/EleutherAI/bergson/pull/662),
  [`7e462e1`](https://github.com/EleutherAI/bergson/commit/7e462e1c1c3861327eead61b3ca4c6b11b87b4ac))

### Refactoring

- Build the unrolled Gauss-Newton worker from the shared run steps
  ([#661](https://github.com/EleutherAI/bergson/pull/661),
  [`5592ef9`](https://github.com/EleutherAI/bergson/commit/5592ef9a9d5b14ca24766d62b87963ccf41ab343))

### Testing

- Load tiny test models from copies under EleutherAI
  ([#659](https://github.com/EleutherAI/bergson/pull/659),
  [`d41d3fd`](https://github.com/EleutherAI/bergson/commit/d41d3fd7842c55a098d9a6475dbdbeb969718a67))


## v2.15.0 (2026-12-30)

### Bug Fixes

- Repair the tests that fail on GPUs and with current transformers
  ([#654](https://github.com/EleutherAI/bergson/pull/654),
  [`fe0ce90`](https://github.com/EleutherAI/bergson/commit/fe0ce903a3829936abd3322da0845bfc186db363))

### Features

- Resume the autocorrelation Hessian fit ([#621](https://github.com/EleutherAI/bergson/pull/621),
  [`132dbc9`](https://github.com/EleutherAI/bergson/commit/132dbc9fb4333ddd07bc2562155c4a18a58fd770))

### Performance Improvements

- Run MoE experts in batches in K-FAC and EK-FAC fits
  ([#653](https://github.com/EleutherAI/bergson/pull/653),
  [`d2fc202`](https://github.com/EleutherAI/bergson/commit/d2fc20276f0f6b300f711485d06b8b5bafae6c91))

### Testing

- Speed up the slowest tests and drop three redundant ones
  ([#657](https://github.com/EleutherAI/bergson/pull/657),
  [`95c355e`](https://github.com/EleutherAI/bergson/commit/95c355ea66636a84d071e25c62076b8d069521b2))


## v2.14.0 (2026-12-30)

### Features

- Allow retrain bank to be built without precomputed scores (#446)
  ([#553](https://github.com/EleutherAI/bergson/pull/553),
  [`4fe4c08`](https://github.com/EleutherAI/bergson/commit/4fe4c087a6a0c3520fb7d69eb8bd40b134cb2627))


## v2.13.3 (2026-12-30)

### Bug Fixes

- Take the validation baseline from the mean query loss and remove ckpt_avg_k
  ([#652](https://github.com/EleutherAI/bergson/pull/652),
  [`d4b2ead`](https://github.com/EleutherAI/bergson/commit/d4b2ead522b63d7c123d7172d56f0fe46e3e7a6a))


## v2.13.2 (2026-12-30)

### Bug Fixes

- Keep activations of modules that send gradients apart from rows in flight
  ([#651](https://github.com/EleutherAI/bergson/pull/651),
  [`617be58`](https://github.com/EleutherAI/bergson/commit/617be58af023acfd268b86c126dbf61afd6a44d8))

### Refactoring

- Give train, MAGIC and validation their own workers
  ([#650](https://github.com/EleutherAI/bergson/pull/650),
  [`be0ea1b`](https://github.com/EleutherAI/bergson/commit/be0ea1bcfb3d3d59969fb3a9cb892480febc02c0))

- Move the trainer out of the magic module ([#649](https://github.com/EleutherAI/bergson/pull/649),
  [`a50284c`](https://github.com/EleutherAI/bergson/commit/a50284c621a890ccf78743f20bcc35e766b054e5))


## v2.13.1 (2026-12-30)

### Bug Fixes

- Load quantized gpt-oss experts and stop test hangs on macOS
  ([#646](https://github.com/EleutherAI/bergson/pull/646),
  [`afff3c6`](https://github.com/EleutherAI/bergson/commit/afff3c6d5c80cd1feb816667628038ac373b76ba))

- Opt-in ASTRA best-iterate selection, CG CPU offload, and damping docs
  ([#647](https://github.com/EleutherAI/bergson/pull/647),
  [`c6d9975`](https://github.com/EleutherAI/bergson/commit/c6d9975453adfc07709b46fe3f2984a262a14ce8))

### Performance Improvements

- Faster EKFAC fits of LoRA models on several GPUs
  ([#608](https://github.com/EleutherAI/bergson/pull/608),
  [`01ad990`](https://github.com/EleutherAI/bergson/commit/01ad990cc685aa72b5b9788daa659338070d1e00))


## v2.13.0 (2026-12-30)

### Features

- Support span attribution for MoE experts ([#645](https://github.com/EleutherAI/bergson/pull/645),
  [`e01985d`](https://github.com/EleutherAI/bergson/commit/e01985d3d7d560ed380647da3903b62094efc166))

### Performance Improvements

- Remove blocking gathers from Kronecker factored Hessian fits
  ([#593](https://github.com/EleutherAI/bergson/pull/593),
  [`ab8cab3`](https://github.com/EleutherAI/bergson/commit/ab8cab3222717053b8ef60795cb502680c5bc22c))


## v2.12.1 (2026-12-30)

### Bug Fixes

- Keep a zero query gradient at zero when unit normalizing at score time
  ([#642](https://github.com/EleutherAI/bergson/pull/642),
  [`222dfe9`](https://github.com/EleutherAI/bergson/commit/222dfe956ba77f5711a0e259e3e1f4ad30373242))

### Documentation

- Host memory under FSDP and ASTRA ([#597](https://github.com/EleutherAI/bergson/pull/597),
  [`02b5cf0`](https://github.com/EleutherAI/bergson/commit/02b5cf0642cbe4a62cc6baa6cc49dd019d3633e7))


## v2.12.0 (2026-12-29)

### Bug Fixes

- Use DTYPE_BY_PRIORITY in get_gradient_dtype
  ([#644](https://github.com/EleutherAI/bergson/pull/644),
  [`1fc1a4a`](https://github.com/EleutherAI/bergson/commit/1fc1a4a6267e728365b0545087d960ab08c8f06e))

### Features

- Support MoE experts held as a ModuleList (Nemotron-H)
  ([#643](https://github.com/EleutherAI/bergson/pull/643),
  [`8dbd9d9`](https://github.com/EleutherAI/bergson/commit/8dbd9d98d11c6c87ee60cf762a453088a7055c9c))


## v2.11.3 (2026-12-23)

### Bug Fixes

- Keep norm tangents in the model dtype in ASTRA and unrolled Gauss-Newton
  ([`1ca95cb`](https://github.com/EleutherAI/bergson/commit/1ca95cbb8d0b157e51bcb477660d3fdcb87a6618))


## v2.11.2 (2026-12-22)

### Bug Fixes

- Match the dense Attributor scores when FAISS is used with a Hessian
  ([#632](https://github.com/EleutherAI/bergson/pull/632),
  [`a8cb7c1`](https://github.com/EleutherAI/bergson/commit/a8cb7c164586ddc1c0b4018aff08f494ca6bba97))


## v2.11.1 (2026-12-06)

### Bug Fixes

- Apply a dense Gram after a global projection again
  ([#622](https://github.com/EleutherAI/bergson/pull/622),
  [`f9fb6de`](https://github.com/EleutherAI/bergson/commit/f9fb6dec09dfb46b366279ebca7f66259643caf3))


## v2.11.0 (2026-11-17)

### Features

- Resume an interrupted Hessian fit ([#617](https://github.com/EleutherAI/bergson/pull/617),
  [`99fc121`](https://github.com/EleutherAI/bergson/commit/99fc121d18980ec786e66815d9233060530750ba))


## v2.10.1 (2026-11-05)

### Bug Fixes

- Wait for gradient copies before the builder reads them
  ([#615](https://github.com/EleutherAI/bergson/pull/615),
  [`c5142ff`](https://github.com/EleutherAI/bergson/commit/c5142ff9616aec892ba9450a9b862743ee2719e7))


## v2.10.0 (2026-11-05)

### Documentation

- Suggest lowering the learning rate to improve metasmoothness
  ([#605](https://github.com/EleutherAI/bergson/pull/605),
  [`7c9c4f3`](https://github.com/EleutherAI/bergson/commit/7c9c4f3e34d3506ebf1749bb995c19a5d9391d28))

- The ASTRA paper's learning rate sweep ([#607](https://github.com/EleutherAI/bergson/pull/607),
  [`a1774da`](https://github.com/EleutherAI/bergson/commit/a1774da77552bd2af2b09b3f696ffe693b7c07c9))

### Features

- Checkpoint and early-stop ASTRA solves ([#610](https://github.com/EleutherAI/bergson/pull/610),
  [`b095e23`](https://github.com/EleutherAI/bergson/commit/b095e23cd1a7faf5e220a0b1420bba49fa9ab9f8))


## v2.9.1 (2026-11-03)

### Bug Fixes

- Allow token budgets above the context length; cap documents per batch in auto_batch_size
  ([#604](https://github.com/EleutherAI/bergson/pull/604),
  [`5447f89`](https://github.com/EleutherAI/bergson/commit/5447f8958e62f62aec6185c3fba740d80e788844))


## v2.9.0 (2026-11-02)

### Features

- Gnh-unroll (novel method) ([#546](https://github.com/EleutherAI/bergson/pull/546),
  [`9c17a5a`](https://github.com/EleutherAI/bergson/commit/9c17a5ad1c38c7f24643489744075a9252b2fc8f))


## v2.8.0 (2026-11-02)

### Features

- Hold ASTRA's factors on CPU to lower peak GPU memory
  ([#594](https://github.com/EleutherAI/bergson/pull/594),
  [`4ae5509`](https://github.com/EleutherAI/bergson/commit/4ae5509afda836fbaa151bc63e530ef08b6a68da))


## v2.7.0 (2026-10-31)

### Features

- Invert the Kronecker factors in the projected space
  ([#543](https://github.com/EleutherAI/bergson/pull/543),
  [`dd3b38f`](https://github.com/EleutherAI/bergson/commit/dd3b38f48a97d500515df5d2c1ef57401c96f332))


## v2.6.0 (2026-10-31)

### Features

- Add a Gemma Scope 2 SAE feature similarity baseline
  ([#579](https://github.com/EleutherAI/bergson/pull/579),
  [`25a5f48`](https://github.com/EleutherAI/bergson/commit/25a5f4832144fc7faef20e23494152f800dbb1c8))


## v2.5.4 (2026-10-31)

### Bug Fixes

- ASTRA under FSDP ([#588](https://github.com/EleutherAI/bergson/pull/588),
  [`320cedb`](https://github.com/EleutherAI/bergson/commit/320cedb97fc9c5abe02403053b405304ce5ea0b8))

### Documentation

- Keep the ASTRA solve with the lowest final objective
  ([#590](https://github.com/EleutherAI/bergson/pull/590),
  [`9248ff2`](https://github.com/EleutherAI/bergson/commit/9248ff27a631bb964124eaee7afe9f31b3abd473))

- Note module batching for influence function Hessians
  ([#592](https://github.com/EleutherAI/bergson/pull/592),
  [`2508f72`](https://github.com/EleutherAI/bergson/commit/2508f72120135323a558e6e62f4bf6f1d9aa81d1))

- Tune the ASTRA lr on the query ([#587](https://github.com/EleutherAI/bergson/pull/587),
  [`f39b22e`](https://github.com/EleutherAI/bergson/commit/f39b22ed9a4e7a85619fe122f7a09cf4504fdb15))


## v2.5.3 (2026-10-29)

### Bug Fixes

- Free merged partition tensors before deleting the partitions
  ([`1104660`](https://github.com/EleutherAI/bergson/commit/11046609b6cb92e7a5073400b96cb4ecaee04e12))

### Documentation

- Fix EKFAC + ASTRA benchmark ([#575](https://github.com/EleutherAI/bergson/pull/575),
  [`69c10de`](https://github.com/EleutherAI/bergson/commit/69c10dec008c7faed2820c52d4057e3f8919f326))

- Score EKFAC + ASTRA from merged query rows
  ([#585](https://github.com/EleutherAI/bergson/pull/585),
  [`2a0c5a7`](https://github.com/EleutherAI/bergson/commit/2a0c5a715c4278cafdc391ec9077fb9cc6ac22a7))


## v2.5.2 (2026-10-28)

### Bug Fixes

- FSDP, rebuild meta buffers without a device argument
  ([#584](https://github.com/EleutherAI/bergson/pull/584),
  [`1128ec4`](https://github.com/EleutherAI/bergson/commit/1128ec4ac79f03f5a188948a00637776cf964fd4))

### Documentation

- Document NCCL_P2P_LEVEL for nodes whose GPUs share no PCIe switch
  ([#581](https://github.com/EleutherAI/bergson/pull/581),
  [`01e4f11`](https://github.com/EleutherAI/bergson/commit/01e4f11efcd21e6831aec4debce4f129d3aa3e11))


## v2.5.1 (2026-10-26)

### Bug Fixes

- Average MoE expert K-FAC covariances over their routed positions
  ([#565](https://github.com/EleutherAI/bergson/pull/565),
  [`f3ffb0a`](https://github.com/EleutherAI/bergson/commit/f3ffb0a41b7a09fb50885495bfcc297bb9b7921b))

- Record each update's LR at its HF step in log_history.json
  ([#567](https://github.com/EleutherAI/bergson/pull/567),
  [`87f6442`](https://github.com/EleutherAI/bergson/commit/87f644294cbc6dd4ee33f12d314e4202be9ea8da))

### Performance Improvements

- Collect garbage once per eigenvector gather
  ([#578](https://github.com/EleutherAI/bergson/pull/578),
  [`be9c733`](https://github.com/EleutherAI/bergson/commit/be9c733accf8ed6ec43ee55e9cb08848c0ce812a))

- Turn off NumPy's huge pages when bergson is imported
  ([#574](https://github.com/EleutherAI/bergson/pull/574),
  [`c2bca7f`](https://github.com/EleutherAI/bergson/commit/c2bca7faa49fd32a5403a901b0242608e2d2e7e3))


## v2.5.0 (2026-10-26)

### Features

- Add LiSSA influence (Bae et al. 2022) to the leaderboard
  ([#568](https://github.com/EleutherAI/bergson/pull/568),
  [`245787f`](https://github.com/EleutherAI/bergson/commit/245787f7d5ea31e48c97e083ea358a517517e87e))


## v2.4.2 (2026-10-26)

### Performance Improvements

- Give each spawned worker its share of the node's cores
  ([#573](https://github.com/EleutherAI/bergson/pull/573),
  [`38c7316`](https://github.com/EleutherAI/bergson/commit/38c7316d3680b7c2b289aeba75220d6a7e805f32))


## v2.4.1 (2026-10-26)

### Documentation

- Give each EkfacConfig projection field its own docstring
  ([#547](https://github.com/EleutherAI/bergson/pull/547),
  [`4ed6a0f`](https://github.com/EleutherAI/bergson/commit/4ed6a0f3d125b5982252aa4b96702643d08bcf78))

- Tune the consistent-scaling ASTRA row; name the CG row EKFAC + CG
  ([#570](https://github.com/EleutherAI/bergson/pull/570),
  [`5582b21`](https://github.com/EleutherAI/bergson/commit/5582b21822dc553c13b8b15de64271a7ea933fb5))

### Performance Improvements

- Start spawned workers in parallel ([#572](https://github.com/EleutherAI/bergson/pull/572),
  [`66bc35a`](https://github.com/EleutherAI/bergson/commit/66bc35a75fa56390bd19b6107c635a8956f3e449))


## v2.4.0 (2026-10-21)

### Features

- ASTRA conjugate-gradient solver; leaderboard rows for paper, consistent and CG ASTRA
  ([#544](https://github.com/EleutherAI/bergson/pull/544),
  [`a11aa35`](https://github.com/EleutherAI/bergson/commit/a11aa35ece86d1d2836da968e2073f2b668be1e0))


## v2.3.1 (2026-10-20)

### Bug Fixes

- Slice saved datasets by split and promote rerun EK-FAC outputs
  ([#564](https://github.com/EleutherAI/bergson/pull/564),
  [`30882a6`](https://github.com/EleutherAI/bergson/commit/30882a65eb59e0fe48665fc571ba95aec4277343))


## v2.3.0 (2026-10-20)

### Bug Fixes

- Forward trust_remote_code when reading the model's max length
  ([#562](https://github.com/EleutherAI/bergson/pull/562),
  [`a20a28e`](https://github.com/EleutherAI/bergson/commit/a20a28e40d2caafe93e0da1b1c1883a3dc93ce5f))

### Features

- Add advantage_column for GRPO rollouts ([#563](https://github.com/EleutherAI/bergson/pull/563),
  [`ddc9cb7`](https://github.com/EleutherAI/bergson/commit/ddc9cb7d5d90a539a509d643ab5846a0c9e499dc))


## v2.2.4 (2026-10-20)

### Bug Fixes

- Probe auto_batch_size with the run's own batches
  ([#561](https://github.com/EleutherAI/bergson/pull/561),
  [`aa76118`](https://github.com/EleutherAI/bergson/commit/aa76118993219386a3cd40526920871381fe7f2a))


## v2.2.3 (2026-10-06)

### Bug Fixes

- Eigendecompose autocorrelation Grams after summing them across ranks
  ([#539](https://github.com/EleutherAI/bergson/pull/539),
  [`4d17bc9`](https://github.com/EleutherAI/bergson/commit/4d17bc9ca18c4b97771b92e9bcacfe206d58ec9a))

### Build System

- Pick the torch build matching the GPU driver in uv pip installs
  ([#520](https://github.com/EleutherAI/bergson/pull/520),
  [`f32e002`](https://github.com/EleutherAI/bergson/commit/f32e002238d2dbbb95e2246afd5712299a1aa9b6))


## v2.2.2 (2026-10-05)

### Bug Fixes

- Load and shard the MAGIC trainer's model without a full replica
  ([#536](https://github.com/EleutherAI/bergson/pull/536),
  [`f3e5a10`](https://github.com/EleutherAI/bergson/commit/f3e5a10439b60602e1eb37ea9a2eb2442c25be33))

### Documentation

- Per-method notes on the leaderboard; fix Adam SOURCE
  ([#521](https://github.com/EleutherAI/bergson/pull/521),
  [`b7245f0`](https://github.com/EleutherAI/bergson/commit/b7245f06b0ec236e009db56dbbbb876136be8a5c))

### Refactoring

- Clarify padding logic ([#523](https://github.com/EleutherAI/bergson/pull/523),
  [`30b6190`](https://github.com/EleutherAI/bergson/commit/30b6190f66d7a0857b08057d3239d886b3faf18a))


## v2.2.1 (2026-09-29)

### Bug Fixes

- Free kept covariances when skipping the eigendecomposition
  ([`ad8ab97`](https://github.com/EleutherAI/bergson/commit/ad8ab97455cde41426ff5586325d137583305579))

### Performance Improvements

- Eigendecompose each module's covariances on its owner
  ([`639710e`](https://github.com/EleutherAI/bergson/commit/639710e3dc75545bf0aa89513f119255b3eff3af))

- Free each covariance once its eigenvectors exist
  ([`7eb8450`](https://github.com/EleutherAI/bergson/commit/7eb845036be41f50fdf52ffd4f718879ef2d605a))

- Keep owned factors on the GPU from the covariance pass to the correction pass
  ([`d639934`](https://github.com/EleutherAI/bergson/commit/d639934429b4ae009b39410b99eb8285c2586ea9))


## v2.2.0 (2026-09-29)

### Features

- Add ASTRA ([#494](https://github.com/EleutherAI/bergson/pull/494),
  [`dbdc2b3`](https://github.com/EleutherAI/bergson/commit/dbdc2b3ad503437ffc265c06710daaa6b0dfcb0c))


## v2.1.1 (2026-09-29)

### Bug Fixes

- Use the EK-FAC inverse in the Adam SOURCE variant
  ([#511](https://github.com/EleutherAI/bergson/pull/511),
  [`08e50ef`](https://github.com/EleutherAI/bergson/commit/08e50effa843f8350332371cd4eef57823778e94))


## v2.1.0 (2026-09-29)

### Features

- Average the factored Hessians over documents
  ([#495](https://github.com/EleutherAI/bergson/pull/495),
  [`e959b2f`](https://github.com/EleutherAI/bergson/commit/e959b2f7e8cdb918301f48ff23479c75603575c4))


## v2.0.4 (2026-09-28)

### Bug Fixes

- Apply --use_tf32_matmuls in spawned workers
  ([`6d4d66d`](https://github.com/EleutherAI/bergson/commit/6d4d66d826fd5d32dfc9ce3ad9f8c4a02196ff9a))


## v2.0.3 (2026-09-27)

### Bug Fixes

- Apply full factored Hessians on each rank in score and build
  ([`0578135`](https://github.com/EleutherAI/bergson/commit/0578135c7278a5448580f6e9278539122b137eff))

- Only add sampled-label losses where the dataset has labels
  ([`a13c9d1`](https://github.com/EleutherAI/bergson/commit/a13c9d13e7be0ce41e3c0026cba66752a7743611))

### Documentation

- Describe from_path as applying full factors on every rank
  ([`c32cdf5`](https://github.com/EleutherAI/bergson/commit/c32cdf5726da03b92b4d945da1737ee6344a47c8))

- Say where sampled labels get a loss
  ([`9318d0b`](https://github.com/EleutherAI/bergson/commit/9318d0b75510374dc0a56889797d287df7728afc))


## v2.0.2 (2026-09-27)

### Bug Fixes

- Give every rank no GPU when CUDA_VISIBLE_DEVICES is empty
  ([`0fc6642`](https://github.com/EleutherAI/bergson/commit/0fc664250733c4393c99d5ae3495ec811725f231))


## v2.0.1 (2026-09-27)

### Performance Improvements

- Give each module's factors to one rank instead of splitting rows
  ([`fda07bf`](https://github.com/EleutherAI/bergson/commit/fda07bfc20e4fc65bce3bd37fe0c1a8394115c02))


## v2.0.0 (2026-09-27)

### Bug Fixes

- Generate projection matrices with random_matrix
  ([`a2d3473`](https://github.com/EleutherAI/bergson/commit/a2d347336fba90fedb130434d21d6b25deb05305))

- Stop a distributed launch as soon as one rank fails
  ([`88addf1`](https://github.com/EleutherAI/bergson/commit/88addf14041911503b73ba7ea4059cb7b3caae29))

### Breaking Changes

- Every random projection matrix changes, so indexes built with projection_dim set by earlier
  versions no longer match new queries and must be rebuilt.


## v1.2.0 (2026-09-25)

### Features

- Global projection for the factored preconditioners
  ([#489](https://github.com/EleutherAI/bergson/pull/489),
  [`8ea162a`](https://github.com/EleutherAI/bergson/commit/8ea162a0b27c957a91f42ce08060e079cce0c301))


## v1.1.0 (2026-09-14)

### Features

- Contrastive queries ([#458](https://github.com/EleutherAI/bergson/pull/458),
  [`c3f1508`](https://github.com/EleutherAI/bergson/commit/c3f15087446bdc127be5f87cca9f3727c0edd5bf))


## v1.0.0 (2026-09-14)

### Features

- One query spec for every attribution pipeline
  ([#465](https://github.com/EleutherAI/bergson/pull/465),
  [`753ad33`](https://github.com/EleutherAI/bergson/commit/753ad33506312852d31b8d298ca82ea340dc3c16))

- Score only the rows an earlier run ranked highest
  ([#463](https://github.com/EleutherAI/bergson/pull/463),
  [`4ceab10`](https://github.com/EleutherAI/bergson/commit/4ceab1085dd5c60854491a46a46e9a22d56e90a5))

### Testing

- Drop assertions that restate dataclass defaults
  ([#466](https://github.com/EleutherAI/bergson/pull/466),
  [`6e33124`](https://github.com/EleutherAI/bergson/commit/6e331247b6d20ccae93f893355b2f0c65da644ac))


## v0.26.3 (2026-09-12)

### Bug Fixes

- NaN with HF when padding rows fill a micro-batch
  ([#461](https://github.com/EleutherAI/bergson/pull/461),
  [`26459f3`](https://github.com/EleutherAI/bergson/commit/26459f3d04e1ed9a8697a87f0f6b8f20914f343f))

- Safer defaults for apply_batch_size and eps_root
  ([#460](https://github.com/EleutherAI/bergson/pull/460),
  [`03980b3`](https://github.com/EleutherAI/bergson/commit/03980b3c2a42fc65094fd986d0d20b1e18c99a26))


## v0.26.2 (2026-09-01)

### Bug Fixes

- Give every process group one collective timeout that survives rank-0-only work
  ([#444](https://github.com/EleutherAI/bergson/pull/444),
  [`c563fbd`](https://github.com/EleutherAI/bergson/commit/c563fbde1b506783ee51fb92f4303f561c78d30a))


## v0.26.1 (2026-08-18)

### Bug Fixes

- Stray barrier in one-shot score savers deadlocks aggregate-query MAGIC
  ([#424](https://github.com/EleutherAI/bergson/pull/424),
  [`3d7ff2a`](https://github.com/EleutherAI/bergson/commit/3d7ff2ac2ef518a3ba6231ddefc8c6f592456c35))


## v0.26.0 (2026-08-07)

### Features

- **validate**: Retrain a slice of the subsets
  ([`ab11f99`](https://github.com/EleutherAI/bergson/commit/ab11f9906df0e2ddc040df628a3e1fcd0b502972))


## v0.25.1 (2026-08-06)

### Bug Fixes

- **magic**: Reject chunked query sets in per-query MAGIC
  ([#418](https://github.com/EleutherAI/bergson/pull/418),
  [`012b54a`](https://github.com/EleutherAI/bergson/commit/012b54adec7e57d98ce4040d87bce20697328229))


## v0.25.0 (2026-08-06)

### Features

- **magic**: Per-token per-query MAGIC, and score-format cleanups
  ([#415](https://github.com/EleutherAI/bergson/pull/415),
  [`b333a20`](https://github.com/EleutherAI/bergson/commit/b333a20b25db4877b947306146211ec797228c15))


## v0.24.6 (2026-08-06)

### Bug Fixes

- **magic**: Write doc_ids.pt on fresh per-token runs
  ([#412](https://github.com/EleutherAI/bergson/pull/412),
  [`80d72ba`](https://github.com/EleutherAI/bergson/commit/80d72bae9168ac9d6cd54e44f43f7e131612921b))


## v0.24.5 (2026-08-06)

### Bug Fixes

- **magic**: Let worker() run on CPU-only machines
  ([#411](https://github.com/EleutherAI/bergson/pull/411),
  [`513954f`](https://github.com/EleutherAI/bergson/commit/513954f250fc62aad26c55800f844f2aee2f6c0f))


## v0.24.4 (2026-08-06)

### Bug Fixes

- **metasmoothness**: Forward grad_accum_steps and max_grad_norm to train
  ([#410](https://github.com/EleutherAI/bergson/pull/410),
  [`c059b63`](https://github.com/EleutherAI/bergson/commit/c059b6377cf56541eca54d7c0bcc5b24758c02b8))


## v0.24.3 (2026-08-06)

### Bug Fixes

- **trainer**: Forward save_interval when fast-forwarding resume schedule
  ([#409](https://github.com/EleutherAI/bergson/pull/409),
  [`eee6d3e`](https://github.com/EleutherAI/bergson/commit/eee6d3ef2fdfdcf1e3856a400da70bf36b13eb35))

- **validate**: Detect per-query .pt scores via the run config
  ([#407](https://github.com/EleutherAI/bergson/pull/407),
  [`94a1b8a`](https://github.com/EleutherAI/bergson/commit/94a1b8a62aa25cb07c4dfd5b1316643990ffe1f9))

### Documentation

- **magic**: Record the WikiText MAGIC LDS in gpt2_wikitext.yaml
  ([#406](https://github.com/EleutherAI/bergson/pull/406),
  [`eeb6cc5`](https://github.com/EleutherAI/bergson/commit/eeb6cc595c12e97ae7caf23198bd256c0dc31e09))

### Testing

- Per-query MAGIC scores only real queries when query set is padded
  ([#405](https://github.com/EleutherAI/bergson/pull/405),
  [`ba22bc0`](https://github.com/EleutherAI/bergson/commit/ba22bc0b334e7f1d6294fbcfd3dd8e99cecc3c1b))


## v0.24.2 (2026-08-04)

### Bug Fixes

- **magic**: Pass grad_accum_steps to per-query query gradients
  ([#403](https://github.com/EleutherAI/bergson/pull/403),
  [`1b7cf60`](https://github.com/EleutherAI/bergson/commit/1b7cf60bf9dfd95b9272712f451616ec8bac80d3))


## v0.24.1 (2026-08-04)

### Bug Fixes

- **magic**: Bound double-backward memory with double_backward_batch_size
  ([#402](https://github.com/EleutherAI/bergson/pull/402),
  [`d1d625c`](https://github.com/EleutherAI/bergson/commit/d1d625c1c4b953b390f38ef225487812c2cf10fa))


## v0.24.0 (2026-08-04)

### Features

- Add per-query MAGIC scoring (query_method="none")
  ([#401](https://github.com/EleutherAI/bergson/pull/401),
  [`3053ade`](https://github.com/EleutherAI/bergson/commit/3053adea586e1d969824c78e5db02d132538ec20))


## v0.23.1 (2026-08-04)

### Bug Fixes

- **magic**: OOM with grad accumulation at large batch size
  ([#400](https://github.com/EleutherAI/bergson/pull/400),
  [`2a7022f`](https://github.com/EleutherAI/bergson/commit/2a7022ff6a5f79dc1ef303b8956da3532d360615))

- **magic**: Preserve fp64 logits in the loss
  ([#399](https://github.com/EleutherAI/bergson/pull/399),
  [`e95e478`](https://github.com/EleutherAI/bergson/commit/e95e4785485da8a909268f14960d05cf2d76e0f4))


## v0.23.0 (2026-08-04)

### Features

- **magic**: Add fp64 precision for ill-conditioned metagradients
  ([#398](https://github.com/EleutherAI/bergson/pull/398),
  [`a153f7f`](https://github.com/EleutherAI/bergson/commit/a153f7f86193afa7745bcfbcac08d1028054a9f1))


## v0.22.1 (2026-08-04)

### Bug Fixes

- Metasmoothness worker no longer re-expands epochs
  ([#397](https://github.com/EleutherAI/bergson/pull/397),
  [`10be667`](https://github.com/EleutherAI/bergson/commit/10be66785660f2515dbaaa27f3a449c9e2e7be01))

### Documentation

- Five-seed replication LDS results ([#395](https://github.com/EleutherAI/bergson/pull/395),
  [`b402f91`](https://github.com/EleutherAI/bergson/commit/b402f91d39e76ad9c84e0b79569e42aba27e1dc3))


## v0.22.0 (2026-08-03)

### Features

- **magic**: Replicate WikiText MAGIC at the paper's eps_root 1e-8
  ([#394](https://github.com/EleutherAI/bergson/pull/394),
  [`cc649d7`](https://github.com/EleutherAI/bergson/commit/cc649d754843bf3cd83f9feef44a2116e99161c0))


## v0.21.2 (2026-08-03)

### Bug Fixes

- Metasmoothness trains with run_magic's epoch pipeline
  ([#393](https://github.com/EleutherAI/bergson/pull/393),
  [`0ec50f4`](https://github.com/EleutherAI/bergson/commit/0ec50f45d3aff460b8ee056d5275d40572ece403))


## v0.21.1 (2026-08-03)

### Bug Fixes

- Source resume polarity ([#390](https://github.com/EleutherAI/bergson/pull/390),
  [`19ecf86`](https://github.com/EleutherAI/bergson/commit/19ecf868649a7f99d532c4f1f1000d3c36eb066c))


## v0.21.0 (2026-08-03)

### Documentation

- 5-seed replication ground truth; validate averages over retrain runs
  ([#385](https://github.com/EleutherAI/bergson/pull/385),
  [`12966d2`](https://github.com/EleutherAI/bergson/commit/12966d296f5c517df279801b4432874a961e50a0))

### Features

- Save_models on every training command; one name for token attribution
  ([#387](https://github.com/EleutherAI/bergson/pull/387),
  [`e429cfc`](https://github.com/EleutherAI/bergson/commit/e429cfc0ca2d03e50c9693c4d9761e7b0d0967eb))


## v0.20.0 (2026-08-03)

### Documentation

- WikiText-2 replication configs ([#381](https://github.com/EleutherAI/bergson/pull/381),
  [`047743a`](https://github.com/EleutherAI/bergson/commit/047743abff75fb21b04718a997f335b302d1f5bd))

### Features

- Expand a step's matrix mapping into one step per grid cell
  ([#386](https://github.com/EleutherAI/bergson/pull/386),
  [`1fb3f39`](https://github.com/EleutherAI/bergson/commit/1fb3f391e13c637a792a871677ef17bc235048d2))


## v0.19.0 (2026-08-02)

### Features

- Adam SOURCE preconditioner and Eq-43 hybrid
  ([#379](https://github.com/EleutherAI/bergson/pull/379),
  [`5d4b765`](https://github.com/EleutherAI/bergson/commit/5d4b76567d64e730014280f34ecd6c1f2708e5ed))

### Testing

- Save_optimizer_state must not hang under FSDP
  ([#380](https://github.com/EleutherAI/bergson/pull/380),
  [`054ebc7`](https://github.com/EleutherAI/bergson/commit/054ebc7c25901a0ae75a3a69cc6ba4957a2328ec))


## v0.18.0 (2026-08-02)

### Features

- Auto-export trainer DCP checkpoints in the SOURCE pipeline
  ([#378](https://github.com/EleutherAI/bergson/pull/378),
  [`92867b2`](https://github.com/EleutherAI/bergson/commit/92867b27c993b6c1df2f184f15479bdf9671efc9))


## v0.17.1 (2026-08-02)

### Bug Fixes

- Score each segment against its own checkpoints' training gradients
  ([#377](https://github.com/EleutherAI/bergson/pull/377),
  [`4d5de7e`](https://github.com/EleutherAI/bergson/commit/4d5de7e33c66eeb47408dcc00e7a641d9e4141b1))


## v0.17.0 (2026-08-02)

### Bug Fixes

- Call save_second_moments_as_optimizer_pt from every rank
  ([#376](https://github.com/EleutherAI/bergson/pull/376),
  [`4174502`](https://github.com/EleutherAI/bergson/commit/41745028e7966538b889e9c29b60ed9ba7421347))

### Features

- Interval save mode for the trainer ([#373](https://github.com/EleutherAI/bergson/pull/373),
  [`8eea5ef`](https://github.com/EleutherAI/bergson/commit/8eea5ef2d5bfe91245454f5c8018376631508a9f))


## v0.16.1 (2026-08-02)

### Bug Fixes

- Normalize SOURCE segment eigenvalues per document
  ([#375](https://github.com/EleutherAI/bergson/pull/375),
  [`ad939f5`](https://github.com/EleutherAI/bergson/commit/ad939f5afc69808d23c26926a5e4b712c6b9fab7))


## v0.16.0 (2026-08-02)

### Features

- **validate**: Save subsets.json by default and reuse it if present
  ([#372](https://github.com/EleutherAI/bergson/pull/372),
  [`781583b`](https://github.com/EleutherAI/bergson/commit/781583bf096f7d5e8315ac049df53de8fdfeeda4))

### Refactoring

- Rename save_retrained_models to save_models
  ([#371](https://github.com/EleutherAI/bergson/pull/371),
  [`d6c3940`](https://github.com/EleutherAI/bergson/commit/d6c3940b0c0baf8a329cb3b75ef64f8eaeb63456))


## v0.15.1 (2026-07-29)

### Bug Fixes

- Import load_from_optimizer lazily to break a spawn-time cycle
  ([#368](https://github.com/EleutherAI/bergson/pull/368),
  [`f824782`](https://github.com/EleutherAI/bergson/commit/f8247824424db8a39216fe6b88228a7740e11536))


## v0.15.0 (2026-07-29)

### Features

- Seamless Bergson Trainer -> SOURCE attribute
  ([#367](https://github.com/EleutherAI/bergson/pull/367),
  [`914c77a`](https://github.com/EleutherAI/bergson/commit/914c77a0eb208194015abc523b9f360a3d0a0bf2))


## v0.14.0 (2026-07-29)

### Features

- MAGIC gradient accumulation ([#357](https://github.com/EleutherAI/bergson/pull/357),
  [`e7d0358`](https://github.com/EleutherAI/bergson/commit/e7d0358cd59b948a299019529f42ad174c89ce59))


## v0.13.4 (2026-07-28)

### Performance Improvements

- Re-use re-train bank losses in `bergson validate`
  ([#365](https://github.com/EleutherAI/bergson/pull/365),
  [`52a5a34`](https://github.com/EleutherAI/bergson/commit/52a5a34bf99a850cf7d502fe65708a6d5ebcf0b7))


## v0.13.3 (2026-07-27)

### Performance Improvements

- Remove torch.compile from normalizers (fixes import on Python 3.14)
  ([#361](https://github.com/EleutherAI/bergson/pull/361),
  [`315088c`](https://github.com/EleutherAI/bergson/commit/315088c21fd17c9d2663b5172214688030baf67d))


## v0.13.2 (2026-07-24)

### Bug Fixes

- Thread hessian_dtype into the EK-FAC lambda collector; add fp64
  ([#356](https://github.com/EleutherAI/bergson/pull/356),
  [`2671534`](https://github.com/EleutherAI/bergson/commit/26715342c5705782814596dde59450b98b1fb675))


## v0.13.1 (2026-07-22)

### Bug Fixes

- Scale random projections by 1/sqrt(p) (Johnson-Lindenstrauss)
  ([#346](https://github.com/EleutherAI/bergson/pull/346),
  [`4b9b255`](https://github.com/EleutherAI/bergson/commit/4b9b255b332d6efb15452873a41afcd57a2ca26e))


## v0.13.0 (2026-07-19)

### Features

- Compress K-FAC IVHP output to match compressed gradient stores
  ([`157fa1b`](https://github.com/EleutherAI/bergson/commit/157fa1b96b80b24648aabf593d3400f83a407666))


## v0.12.1 (2026-07-18)

### Bug Fixes

- Correctly differentiate cross-rank gradient sync in MAGIC's backward-through-training
  ([`bfc2938`](https://github.com/EleutherAI/bergson/commit/bfc29381bc2436310ef0b554716177ee858711e4))


## v0.12.0 (2026-07-18)

### Features

- Add mix_hessians toggle to TrackStar pipeline
  ([`08e9e23`](https://github.com/EleutherAI/bergson/commit/08e9e23876320b731c662b1466bfdbb4bdd7c617))

### Refactoring

- Use invert_psd_matrix in semantic scoring examples
  ([`d005091`](https://github.com/EleutherAI/bergson/commit/d0050914b1d419c25ea768b98f78ab7e305c931d))


## v0.11.1 (2026-07-18)

### Bug Fixes

- Optimizer-state loading — orientation, HF param groups, PEFT, FSDP
  ([`342a216`](https://github.com/EleutherAI/bergson/commit/342a2160a07af76f7b5c31e6b221a9d7251f9b83))


## v0.11.0 (2026-07-17)

### Features

- Custom gradient store class
  ([`3ae519c`](https://github.com/EleutherAI/bergson/commit/3ae519c57e45090ea153d15bc0ba24c97b8e0937))


## v0.10.2 (2026-07-11)

### Bug Fixes

- Update bergson
  ([`ab4b933`](https://github.com/EleutherAI/bergson/commit/ab4b933083f52c8be144ebd25b2c7cb5c7d0a1f4))

### Documentation

- Add Known limitations section (MoE fused experts, FSDP host-RAM load)
  ([`290140a`](https://github.com/EleutherAI/bergson/commit/290140abbb605f97fddbf83d4839838199783dcd))

- Compact MoE limitation, drop FSDP host-RAM limitation
  ([`1f573ba`](https://github.com/EleutherAI/bergson/commit/1f573ba0c9ef0ffb9f5e0b998704445b7203b8e3))


## v0.10.1 (2026-07-09)

### Bug Fixes

- Load mmap'd FAISS ANN indices on CPU without crashing
  ([`12e54ac`](https://github.com/EleutherAI/bergson/commit/12e54acdf8345405c06a16c5a4d52be7903642a7))

### Documentation

- Drop redundant inline comments at index_to_device call sites
  ([`2ebc293`](https://github.com/EleutherAI/bergson/commit/2ebc293fb936f88c4ec7987f354df5fc7685a2d4))

- Trim index_to_device docstring
  ([`5ecc0b0`](https://github.com/EleutherAI/bergson/commit/5ecc0b0f6b3531688ee060453ed258bab7f996eb))

### Refactoring

- Keep symmetric index_to_device, fix the bug at the __init__ call site
  ([`50345cf`](https://github.com/EleutherAI/bergson/commit/50345cf6d09ce87fac16224ba4242b479d7c264c))

- Make index_to_device self-guarding (no-op when already on target)
  ([`fc43de6`](https://github.com/EleutherAI/bergson/commit/fc43de6aa02c345f0aed41459eec48f99b5a6501))

- Rename index_to_device -> index_to_gpu, drop dead CPU branch
  ([`080bbf0`](https://github.com/EleutherAI/bergson/commit/080bbf0380e5f77ab9b62a1c5cc859a935b32e45))

### Testing

- Cover the index_to_device op path, not just the no-op
  ([`64484d8`](https://github.com/EleutherAI/bergson/commit/64484d8e2968ad8eb7847ef35b32fa7b2ce50ba2))


## v0.10.0 (2026-06-05)

### Features

- Consolidate per-run YAMLs into one reproducible config.yaml
  ([`d33a6bb`](https://github.com/EleutherAI/bergson/commit/d33a6bb056a617e212f2d811187eefcde36cfdad))


## v0.9.1 (2026-04-10)

### Bug Fixes

- Preconditioner bug in attributor.py
  ([`6232d1e`](https://github.com/EleutherAI/bergson/commit/6232d1e3464ec4fc9056a5c45b5efc7b4c421318))


## v0.9.0 (2026-03-18)

### Bug Fixes

- Release
  ([`dec3df9`](https://github.com/EleutherAI/bergson/commit/dec3df98a0707f0058bf193c27ef4f4e50fab6ac))

### Features

- Add flag to enable TF32
  ([`35ab164`](https://github.com/EleutherAI/bergson/commit/35ab16400afda484ccff717b7a4b48ae6f06811d))


## v0.8.1 (2026-03-18)

### Bug Fixes

- Release bergson without pinned transformers
  ([`ef9dc9a`](https://github.com/EleutherAI/bergson/commit/ef9dc9a6bd4604162fcd9c1ba5bcca18f3936455))


## v0.8.0 (2026-03-08)

### Features

- Set default precision to fp32 in IndexConfig and ScoreConfig
  ([`92d4807`](https://github.com/EleutherAI/bergson/commit/92d4807df7b73cee21c6e375c79454b021998671))


## v0.7.2 (2026-03-04)


## v0.7.1 (2026-03-03)

### Bug Fixes

- Always compute mixing coefficient in Trackstar pipeline
  ([`c990375`](https://github.com/EleutherAI/bergson/commit/c990375e69d309f348c489f9bfc9cf9cddc28f6d))


## v0.7.0 (2026-03-03)

### Bug Fixes

- Standardize trace collector preconditioning
  ([`6a14e53`](https://github.com/EleutherAI/bergson/commit/6a14e534a403c72bae4a340009ab84d385b7928b))

### Features

- Enable trackstar
  ([`2dd26d3`](https://github.com/EleutherAI/bergson/commit/2dd26d31fe4f88d1f2d19537958208b914cec2c8))


## v0.6.2 (2026-03-02)

### Bug Fixes

- Convert PyArrow Column to list in allocate_batches
  ([`7fe4dd3`](https://github.com/EleutherAI/bergson/commit/7fe4dd32181c5bc7ce5684e452bc442862e22e7f))

- Convert PyArrow columns to list at callsites of allocate_batches
  ([`5d734dc`](https://github.com/EleutherAI/bergson/commit/5d734dc23bb083819890ca17d1b44f377ae35d69))

- Remove redundant zero-fill loop in MemmapSequenceScoreWriter
  ([`558829f`](https://github.com/EleutherAI/bergson/commit/558829f717f8679d517765d5c3d9beac2f2249b2))

- Use [:] instead of list() for consistency
  ([`c76d131`](https://github.com/EleutherAI/bergson/commit/c76d131c357b6b8e7880da48b4640510ffe5a654))


## v0.6.1 (2026-03-02)

### Bug Fixes

- Unpin transformers by explicitly setting float32 dtype in tests
  ([`0b6c226`](https://github.com/EleutherAI/bergson/commit/0b6c22615b7cce4ca62f71cb93847e3027fa68ba))


## v0.6.0 (2026-02-17)

### Bug Fixes

- Use _csv._writer type for csv_recorder annotation
  ([`6e6289c`](https://github.com/EleutherAI/bergson/commit/6e6289c266b36304a6d79a35bb6b9fe3c35fa95a))

### Continuous Integration

- Pin pyright version and fix faiss type error
  ([`b9f54cf`](https://github.com/EleutherAI/bergson/commit/b9f54cf9e7caf3c13af78f1a2d3d766f2055c3da))

- Use Python 3.11 for typechecking
  ([`9ef4122`](https://github.com/EleutherAI/bergson/commit/9ef4122903eed2ecf496f803c5d1aba4c62295cb))

- Use Python 3.11 for typechecking
  ([`ea50dd8`](https://github.com/EleutherAI/bergson/commit/ea50dd8ed9dc02b0f21ce7621f7d0ff53622ea87))

### Features

- Add --record flag to query CLI for saving results to CSV
  ([`59770ff`](https://github.com/EleutherAI/bergson/commit/59770ff88c5dbfffabd6ce0f51e5a56edbae2c0b))

### Refactoring

- Replace try/finally CSV block with context manager
  ([`6431320`](https://github.com/EleutherAI/bergson/commit/6431320b7c167191b157b3fc53013818ecdd5135))


## v0.5.2 (2026-02-17)

### Bug Fixes

- Pass batches to CollectorComputer in fit_normalizers
  ([`c95d5d4`](https://github.com/EleutherAI/bergson/commit/c95d5d498ad900af8a95902535fdfe740696088f))

### Continuous Integration

- Improve Claude workflows (fetch-depth, timeout, max-turns, pip install)
  ([`7a315e5`](https://github.com/EleutherAI/bergson/commit/7a315e58758fac24f76400043eeac559380a2952))

- Run tests and typechecking in parallel
  ([`e690fc0`](https://github.com/EleutherAI/bergson/commit/e690fc0bed99ff5e705e8e82d790e961f3ceba33))


## v0.5.1 (2026-01-30)

### Bug Fixes

- Release
  ([`f0ad2be`](https://github.com/EleutherAI/bergson/commit/f0ad2bee12b0eb16f1c211a891b8bd78e89ea45e))


## v0.5.0 (2026-01-08)

### Features

- Add optimizer-aware gradients
  ([`497edab`](https://github.com/EleutherAI/bergson/commit/497edab8f2ca19d8fcb1d409fbd99452a929584e))


## v0.4.6 (2026-01-06)

### Bug Fixes

- Update build.yml
  ([`ba4cd5a`](https://github.com/EleutherAI/bergson/commit/ba4cd5ad49d36595c5ea063037eb832aa3a1a3b4))


## v0.4.5 (2026-01-06)

### Bug Fixes

- Always use unstructured gradients in score
  ([`595ed92`](https://github.com/EleutherAI/bergson/commit/595ed92deb06278f343a489f782e318916036eb2))


## v0.4.4 (2026-01-05)

### Bug Fixes

- Release bergson
  ([`c9040a6`](https://github.com/EleutherAI/bergson/commit/c9040a6dc12bea49b8f3e4bf8efbe82c92022bca))


## v0.4.3 (2026-01-05)

### Bug Fixes

- Release bergson
  ([`350dafe`](https://github.com/EleutherAI/bergson/commit/350dafe9c419ac3a874848a9d355af52de2407bb))


## v0.4.2 (2025-12-22)

### Bug Fixes

- Unit normalize in float32
  ([`cae8352`](https://github.com/EleutherAI/bergson/commit/cae8352c783cd68516ccab18a6746ba974455043))


## v0.4.1 (2025-12-20)

### Bug Fixes

- Pin transformers to avoid fp error bug
  ([`9feac20`](https://github.com/EleutherAI/bergson/commit/9feac20e237d66825a5d16c385e4174bb02f4705))


## v0.4.0 (2025-12-03)

### Features

- Enable specifying a custom tokenizer
  ([`9781a55`](https://github.com/EleutherAI/bergson/commit/9781a5538491aae3bf53af8247ae2509fe801b59))


## v0.3.0 (2025-12-03)

### Features

- Release bergson
  ([`64b5baf`](https://github.com/EleutherAI/bergson/commit/64b5baf4aa998c4e7573e24dcda939e74185c5f4))


## v0.2.0 (2025-11-13)

### Features

- Add on-the-fly queries
  ([`0ce0ee2`](https://github.com/EleutherAI/bergson/commit/0ce0ee2a0ec151f3fa0e6ee1eef3810408a54128))


## v0.1.1 (2025-10-16)

### Bug Fixes

- Simplify query
  ([`fd37173`](https://github.com/EleutherAI/bergson/commit/fd37173bf7c3d25daa6af065e7f261f2b774ce69))


## v0.1.0 (2025-10-16)

### Features

- Add on-the-fly queries
  ([`294661e`](https://github.com/EleutherAI/bergson/commit/294661e1d7ad7220917562991a1c7582b6181632))


## v0.0.0 (2025-10-07)
