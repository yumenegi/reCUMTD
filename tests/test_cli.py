import sys
from importlib.util import find_spec

import pytest

from sim import cli


@pytest.mark.parametrize(
    "learner,filename",
    [
        ("contextual", "rl-contextual.json"),
        ("legacy", "rl-policy.json"),
        pytest.param(
            "neural",
            "rl-neural.json",
            marks=pytest.mark.skipif(
                find_spec("torch") is None, reason="optional neural extra"
            ),
        ),
    ],
)
def test_training_can_use_a_control_other_than_illini_union(
    line, tmp_path, monkeypatch, learner, filename
):
    line["kept_days"] = ["2026-11-12"]
    monkeypatch.setattr(cli, "calibration", lambda *args: line)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sim",
            "train",
            "--learner",
            learner,
            "--controls",
            "D",
            "--episodes",
            "2",
            "--output",
            str(tmp_path),
        ],
    )
    cli.main()
    assert (tmp_path / filename).exists()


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


@pytest.mark.parametrize(
    "learner",
    [
        "legacy",
        "contextual",
        pytest.param(
            "neural",
            marks=pytest.mark.skipif(
                find_spec("torch") is None, reason="optional neural extra"
            ),
        ),
    ],
)
def test_first_comparison_trains_and_second_reuses_model(
    line, tmp_path, monkeypatch, learner
):
    line.update(
        {
            "kept_days": ["2026-11-12"],
            "observed": [{"observed_s": 600, "scheduled_s": 600}] * 10,
        }
    )
    monkeypatch.setattr(cli, "calibration", lambda *args: line)
    monkeypatch.setattr(cli, "write_report", lambda *args: None)
    calls = []
    original = cli.learning.train

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cli.learning, "train", counted)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sim",
            "compare",
            "--policies",
            "rl",
            "--learner",
            learner,
            "--episodes",
            "2",
            "--replications",
            "2",
            "--output",
            str(tmp_path),
        ],
    )
    cli.main()
    cli.main()
    assert len(calls) == 1
