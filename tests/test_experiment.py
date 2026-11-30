import json
from html.parser import HTMLParser

import pytest

from sim.experiment import compare, interval
from sim.model import Scenario
from sim.report import write_report


def test_paired_differences_and_single_replication(line):
    line["observed"] = [{"observed_s": 600, "scheduled_s": 600}] * 10
    report, _ = compare(line, Scenario(), ["none", "headway"], [12, 13], (2,))
    baseline, policy = report["summary"]
    assert baseline["paired_delta_cv_h"]["mean"] == 0
    rows = report["replications"]
    expected = (
        (rows[2]["cv_h"] - rows[0]["cv_h"]) + (rows[3]["cv_h"] - rows[1]["cv_h"])
    ) / 2
    assert policy["paired_delta_cv_h"]["mean"] == pytest.approx(expected)
    assert interval([123])["ci95"] is None


def test_offline_report_and_machine_readable_exports(line, tmp_path):
    line.update(
        {
            "observed": [{"observed_s": 600, "scheduled_s": 600, "ratio": 1}] * 10,
            "direction": "0",
            "snapshot_latest_local": "2026-11-16T16:23:58-06:00",
            "kept_days": ["2026-11-12"],
            "days": [],
            "assumptions": [],
            "schedule_fallback_stops": [],
            "poll_gap_excluded_headways": 0,
            "dataset_commit": "fixture",
            "snapshot_sha256": "fixture",
        }
    )
    report, examples = compare(line, Scenario(), ["none", "headway"], [12], (2,))
    write_report(tmp_path, report, examples, None)
    parsed = json.loads((tmp_path / "results.json").read_text())
    assert parsed["evaluation_seeds"] == [12]
    assert (tmp_path / "example-events.csv").exists()
    content = (tmp_path / "report.html").read_text()
    assert "Paired policy comparison" in content
    assert "${comparison_rows}" not in content
    assert "RL training history" not in content

    class Scripts(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "script":
                assert "src" not in dict(attrs), (
                    "offline report must not load remote scripts"
                )

    Scripts().feed(content)
    playback = (tmp_path / "playback.html").read_text()
    Scripts().feed(playback)
    assert "plotly" not in playback.lower()
    assert "<canvas" not in playback
    assert 'id="bus-strip"' in playback
    assert 'id="bus-time"' in playback
