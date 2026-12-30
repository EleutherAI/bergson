"""Start ``spawn`` worker processes from a server that has imported bergson.

A spawned process imports torch, transformers and bergson before it runs, which
takes longer than most of the tests that start one. The server imports them once
per pytest process and forks every worker, before CUDA is initialized.
"""

import multiprocessing
import os
import pickle
import subprocess
import sys
import tempfile
from multiprocessing import forkserver
from multiprocessing.context import ForkServerProcess, SpawnContext
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

from bergson.__main__ import main

from .cli_command import bergson_cmd, bergson_env

PRELOAD = [
    "tests.warm_workers",
    "bergson",
    "bergson.approx_unrolling.approx_unrolling_math",
    "bergson.hessians.pipeline",
    "bergson.magic.cli",
    "bergson.magic.metasmoothness",
    "bergson.score.score",
    "matplotlib.figure",
    "pytest",
]


class WarmProcess(ForkServerProcess):
    """A forked worker with the environment its parent had at ``start``, as a
    spawned one has. ``launch_distributed_run`` picks each worker's GPU there."""

    def start(self):
        environ = dict(os.environ)
        # The server takes its import path from the environment
        os.environ["PYTHONPATH"] = bergson_env()["PYTHONPATH"]
        try:
            forkserver.ensure_running()
        finally:
            os.environ.pop("PYTHONPATH")
            os.environ.update(environ)
        super().start()

    def __reduce__(self):
        return _load_process, (
            dict(os.environ),
            bytes(ForkingPickler.dumps(self.__dict__)),
        )


def _load_process(environ: dict[str, str], state: bytes) -> WarmProcess:
    # Loading the state imports the worker's test module, whose skip conditions
    # initialize CUDA with the GPUs visible at that point.
    os.environ.clear()
    os.environ.update(environ)
    process = WarmProcess.__new__(WarmProcess)
    process.__dict__.update(pickle.loads(state))
    return process


def use_warm_workers() -> None:
    """Make this process's ``spawn`` contexts start ``WarmProcess``es. macOS
    libraries crash in forked processes, so only on Linux."""
    if sys.platform != "linux":
        return
    multiprocessing.set_forkserver_preload(PRELOAD)
    SpawnContext.Process = WarmProcess  # type: ignore[misc]


def _run_cli(args: tuple[str, ...], cwd: Path, stdout: Path, stderr: Path) -> None:
    os.chdir(cwd)
    for path, stream in ((stdout, sys.stdout), (stderr, sys.stderr)):
        with open(path, "w") as f:
            os.dup2(f.fileno(), stream.fileno())
    sys.argv = ["bergson", *args]
    main()


def run_bergson(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``bergson <args>`` in its own process, warm where that is possible."""
    if sys.platform != "linux":
        cmd = bergson_cmd(*args)
        return subprocess.run(
            cmd, cwd=cwd, env=bergson_env(), capture_output=True, text=True
        )
    with tempfile.TemporaryDirectory() as logs:
        out, err = Path(logs, "stdout"), Path(logs, "stderr")
        process = WarmProcess(target=_run_cli, args=(args, cwd, out, err))
        process.start()
        process.join()
        return subprocess.CompletedProcess(
            ["bergson", *args], process.exitcode, out.read_text(), err.read_text()
        )
