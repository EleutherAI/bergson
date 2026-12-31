Always test your changes. Ensure your scripts or CLI commands run without issues for 3 minutes+ (at minimum).

Compare comments to human-written examples in the codebase and match style: imperative summary line, second paragraph only for a mechanism you can't derive.

Don't coin terms or use jargon. Don't write code or comments containing specialized terms not already in the codebase without permission.

EK-FAC factors and ASTRA's Gauss-Newton products are on the same scale when using the conventional settings rather than the exact paper replication (see the Bergson leaderboard for an example). For example, in a 7B model we tested, tr G / tr P was 0.75. When ASTRA only tolerates tiny step sizes or its objective at the EK-FAC solution is hundreds of times its linear term, that is curvature EK-FAC misses along the directions its own inverse amplifies, which ASTRA exists to correct: don't rescale the factors or look for a scaling bug.

## Project Structure and Conventions

Consider writing a new CLI tool if you add a standalone, complex feature used in more than one place.

Put imports at the top of the file unless you have a very good reason to do otherwise.

# Development

Never run an unbounded background wait. Any run_in_background waiter/poll loop must have a hard deadline that makes it exit and return control, and a process-liveness check (kill -0/pgrep) as a terminal condition. Prefer the Monitor tool for watches.

Use `pre-commit run --all-files` if you forget to install pre-commit and it doesn't run in the hook.

Ensure logs, scripts, data, and other files not ready for production are added to directories present in the .gitignore.

Don't remove large datasets from the HF cache without asking.

When you write a script that launches a CLI command via a subprocess, print the CLI command so it can be easily reproduced.

### Tests

Mark tests requiring GPUs with `@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")`.

Mark tests that need several GPUs with `@requires_gpus(n)` from `tests/multi_gpu.py`, which also stops two of them running at once. Run CLI commands with `run_bergson` from `tests/warm_workers.py`, not `subprocess`, unless the test is about starting processes.

Accelerate tests with `pytest -n 8 --dist loadgroup` or similar.

Load tiny test models from the copies under `EleutherAI/` on the Hugging Face hub (`tiny-Phi3ForCausalLM-3`, `tiny-GptOssForCausalLM`, `tiny-GPTNeoXForCausalLM`, `tiny-LlamaForCausalLM-3.2`, `tiny-random-Lfm2ForCausalLM`, `tiny-random-gpt2`). Don't point tests at other organizations' test repositories (`trl-internal-testing`, `hf-internal-testing`, ...): they get renamed and re-uploaded with different sizes. If a test needs a new tiny model, copy it to `EleutherAI/` first.

### Environment Setup

You can pull secrets from .env.

Install with `uv pip install -e ".[dev]"` and run with `uv run --no-sync`. `uv sync` and plain `uv run` install a torch build that may not match local drivers.
