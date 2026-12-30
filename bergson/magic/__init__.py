from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..training.data_stream import DataStream as DataStream
    from ..training.dtensor_patch import apply_dtensor_patch as apply_dtensor_patch
    from ..training.optim import muon as muon
    from ..training.trainer import BackwardState as BackwardState
    from ..training.trainer import Trainer as Trainer
    from ..training.trainer import TrainerState as TrainerState
    from ..training.trainer import prepare_trainer as prepare_trainer
    from .cli import MagicConfig as MagicConfig
    from .cli import run_magic as run_magic

_module_map = {
    "MagicConfig": ".cli",
    "run_magic": ".cli",
    "DataStream": "..training.data_stream",
    "apply_dtensor_patch": "..training.dtensor_patch",
    "muon": "..training.optim",
    "BackwardState": "..training.trainer",
    "Trainer": "..training.trainer",
    "TrainerState": "..training.trainer",
    "prepare_trainer": "..training.trainer",
}


def __getattr__(name: str):
    if name in _module_map:
        import importlib

        module = importlib.import_module(_module_map[name], package=__name__)
        return getattr(module, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
