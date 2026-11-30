import sys

import pytest

from sim import cli


def test_training_can_use_a_control_other_than_illini_union(
    line, tmp_path, monkeypatch
):
    line["kept_days"] = ["2026-11-12"]
    monkeypatch.setattr(cli, "calibration", lambda *args: line)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sim",
            "train",
            "--controls",
            "D",
            "--episodes",
            "2",
            "--output",
            str(tmp_path),
        ],
    )
    cli.main()
    assert (tmp_path / "rl-policy.json").exists()


def test_hybrid_comparison_requires_its_main_control(
    line, tmp_path, monkeypatch, capsys
):
    line["kept_days"] = ["2026-11-12"]
    monkeypatch.setattr(cli, "calibration", lambda *args: line)
    monkeypatch.setattr(
        sys, "argv", ["sim", "compare", "--controls", "D", "--output", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "require Illini Union" in capsys.readouterr().err
