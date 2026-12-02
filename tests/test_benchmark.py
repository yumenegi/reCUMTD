import json
import sys

from sim import benchmark


def test_multi_seed_benchmark_uses_the_same_evaluation_seeds(
    line, tmp_path, monkeypatch
):
    line.update(
        {
            "gtfs": [],
            "snapshot_sha256": "fixture",
            "dataset_commit": "fixture",
            "kept_days": ["2026-11-12"],
        }
    )
    monkeypatch.setattr(benchmark, "calibration", lambda *args: line)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--episodes",
            "2",
            "--replications",
            "2",
            "--training-seeds",
            "42",
            "--directions",
            "0",
            "--output",
            str(tmp_path),
        ],
    )
    benchmark.main()
    report = json.loads((tmp_path / "results.json").read_text())
    assert len(report["replications"]) == 12
    assert len(report["models"]) == 2
    for method in ("none", "legacy", "contextual", "analytical-prior"):
        assert [r["seed"] for r in report["replications"] if r["method"] == method] == [
            50000,
            50001,
        ]
