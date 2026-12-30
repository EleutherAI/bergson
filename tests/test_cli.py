"""Regression test: verify all CLI subcommands can construct their argument parser."""

import pytest
from simple_parsing import ArgumentParser, ConflictResolution

from bergson.__main__ import Main

SUBCOMMANDS = [
    "build",
    "ekfac",
    "gnh-unroll",
    "hessian",
    "influence",
    "magic",
    "query",
    "reduce",
    "score",
    "trackstar",
    "test_model_configuration",
]


@pytest.mark.parametrize("cmd", SUBCOMMANDS)
def test_cli_help(cmd, capsys):
    """Each subcommand should produce --help output without crashing."""
    parser = ArgumentParser(conflict_resolution=ConflictResolution.EXPLICIT)
    parser.add_arguments(Main, dest="prog")
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args([cmd, "--help"])
    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_train_and_query_dataset_flags_stay_apart():
    """``--data.dataset`` feeds the training set, ``--query.dataset`` the query."""
    parser = ArgumentParser(conflict_resolution=ConflictResolution.EXPLICIT)
    parser.add_arguments(Main, dest="prog")
    args = parser.parse_args(
        ["magic", "runs/x", "--data.dataset", "train-ds", "--query.dataset", "query-ds"]
    )
    cfg = args.prog.command
    assert (cfg.data.dataset, cfg.query.dataset) == ("train-ds", "query-ds")
