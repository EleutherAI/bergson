"""Score the gradients each training chunk had when it was trained on.

Step ``s`` of the fine-tuning run trains on rows ``[s * batch_size, (s + 1) *
batch_size)`` of the shuffled training stream, starting from the weights in
``checkpoint-<s>`` of every_step.yaml (``checkpoint-0`` is the base model).
This script scores those rows at those weights against the test query
gradients, once per step, and sums each chunk's scores over its epochs.

    python examples/gpt2_wikitext_leaderboard/training_gradients.py stream
    python examples/gpt2_wikitext_leaderboard/training_gradients.py score \
        --name training_gradient_ekfac \
        --hessian runs/compare_wikitext/ekfac/hessian/kfac
    python examples/gpt2_wikitext_leaderboard/training_gradients.py combine \
        --name training_gradient_ekfac

``stream`` writes the training stream in the order the run consumed it.
``score`` runs one ``bergson`` score per step, preconditioning the query with
``--hessian`` if given. ``combine`` writes ``<root>/<name>/scores``, a
``[chunks, queries]`` store signed so that proponents are negative.
"""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import yaml
from datasets import load_dataset, load_from_disk

from bergson.data import load_scores
from bergson.score.score_writer import save_sequence_scores
from bergson.training.data_stream import shuffled_epochs

DATASET = "EleutherAI/bergson-wikitext-512-chunks"


def write_stream(args: argparse.Namespace) -> None:
    data = load_dataset(DATASET, split="train")
    data = data.add_column("chunk", list(range(len(data))))
    stream = shuffled_epochs(data, args.seed, args.num_epochs)
    np.save(args.root / "stream_chunks.npy", np.array(stream["chunk"]))
    stream.remove_columns("chunk").save_to_disk(str(args.root / "stream"))
    print(f"Saved {len(stream)} stream rows -> {args.root / 'stream'}")


def step_config(args: argparse.Namespace, step: int) -> dict:
    lo, hi = step * args.batch_size, (step + 1) * args.batch_size
    run_path = str(args.root / args.name / f"step_{step}")
    preprocess: dict = {"unit_normalize": False}
    if args.hessian:
        preprocess |= {
            "hessian_path": args.hessian,
            "ev_correction": True,
            "inversion_cfg": {"damping_factor": 0.1},
        }
    score = {
        "index_cfg": {
            "run_path": run_path,
            "model": f"{args.checkpoints}/checkpoint-{step}",
            "overwrite": True,
            "projection_dim": 0,
            "token_batch_size": 1024,
            "max_batch_size": 64,
            "filter_modules": "lm_head",
            "distributed": {"nproc_per_node": 1, "nnode": 1},
            "data": {
                "dataset": str(args.root / "stream"),
                "split": f"train[{lo}:{hi}]",
                "chunk_length": 0,
            },
        },
        "score_cfg": {
            "query_path": args.query,
            "batch_size": 1024,
            "query_batch_size": 64,
        },
        "preprocess_cfg": preprocess,
    }
    return {"run_path": run_path, "steps": [{"score": score}]}


def score_steps(args: argparse.Namespace) -> None:
    num_steps = len(load_from_disk(str(args.root / "stream"))) // args.batch_size
    cfg_dir = args.root / args.name / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for step in range(num_steps):
        if (cfg_dir / f"step_{step}.done").exists():
            continue
        cfg_path = cfg_dir / f"step_{step}.yaml"
        cfg_path.write_text(yaml.safe_dump(step_config(args, step), sort_keys=False))
        pending.append(cfg_path)

    # One step per GPU at a time.
    for i in range(0, len(pending), args.gpus):
        procs = []
        for gpu, cfg_path in enumerate(pending[i : i + args.gpus]):
            print(f"CUDA_VISIBLE_DEVICES={gpu} bergson {cfg_path}", flush=True)
            env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}
            log = open(cfg_path.with_suffix(".log"), "w")
            procs.append(
                subprocess.Popen(
                    ["bergson", str(cfg_path)], env=env, stdout=log, stderr=log
                )
            )
        for proc, cfg_path in zip(procs, pending[i : i + args.gpus]):
            if proc.wait() != 0:
                raise RuntimeError(f"bergson {cfg_path} failed; see its .log")
            cfg_path.with_suffix(".done").touch()


def combine(args: argparse.Namespace) -> None:
    chunks = np.load(args.root / "stream_chunks.npy")
    num_chunks = int(chunks.max()) + 1
    num_epochs = len(chunks) // num_chunks
    total = None
    for step in range(len(chunks) // args.batch_size):
        rows = np.asarray(load_scores(args.root / args.name / f"step_{step}")[:])
        if total is None:
            total = np.zeros((num_epochs, num_chunks, rows.shape[1]), np.float64)
        lo = step * args.batch_size
        ids = chunks[lo : lo + args.batch_size]
        total[lo // num_chunks, ids] = rows
    assert total is not None
    np.save(args.root / args.name / "scores_by_epoch.npy", total.astype(np.float32))
    save_sequence_scores(
        args.root / args.name / "scores", -total.sum(0).astype(np.float32)
    )
    print(f"Saved scores {total.shape[1:]} -> {args.root / args.name / 'scores'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["stream", "score", "combine"])
    ap.add_argument("--root", type=Path, default=Path("runs/compare_wikitext"))
    ap.add_argument("--name", help="Row name; scores go to <root>/<name>.")
    ap.add_argument("--hessian", help="Factors to precondition the query with.")
    ap.add_argument("--query", default="runs/compare_wikitext/ekfac/query")
    ap.add_argument(
        "--checkpoints", default="runs/compare_wikitext/every_step/exported"
    )
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpus", type=int, default=4)
    args = ap.parse_args()
    {"stream": write_stream, "score": score_steps, "combine": combine}[args.command](
        args
    )


if __name__ == "__main__":
    main()
