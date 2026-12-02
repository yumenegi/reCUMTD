"""Write machine-readable exports and render the standalone report template."""

import csv
import html
import json
from importlib.resources import files
from pathlib import Path
from string import Template

from plotly.offline import get_plotlyjs

from sim.charts import build_charts
from sim.playback import render_playback
from sim.policies import POLICIES


def csv_file(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output: Path, report: dict, examples: dict, training: dict | None):
    output.mkdir(parents=True, exist_ok=True)
    bulky = {"iu_headways", "route_cv"}
    (output / "results.json").write_text(
        json.dumps({k: v for k, v in report.items() if k not in bulky}, indent=2)
    )
    csv_file(output / "replications.csv", report["replications"])
    csv_file(output / "iu-headways.csv", report["iu_headways"])
    csv_file(output / "route-cv.csv", report["route_cv"])
    csv_file(output / "observed.csv", report["calibration"]["observed"])
    flat = []
    for row in report["summary"]:
        item = {"policy": row["policy"], "replications": row["replications"]}
        for key, value in row.items():
            if isinstance(value, dict):
                item[key] = value["mean"]
                item[f"{key}_ci95"] = value["ci95"]
        flat.append(item)
    csv_file(output / "summary.csv", flat)
    events = []
    c = report["calibration"]
    for policy, result in examples.items():
        for m in range(len(result.departures)):
            for n, stop in enumerate(c["stop_ids"]):
                events.append(
                    {
                        "policy": policy,
                        "seed": result.seed,
                        "bus": m,
                        "stop_id": stop,
                        "arrival_s": result.arrivals[m, n],
                        "departure_s": result.departures[m, n],
                        "hold_s": result.holds[m, n],
                        "load": result.loads[m, n],
                        "boarded": result.boards[m, n],
                        "alighted": result.alights[m, n],
                        "queue": result.queues[m, n],
                    }
                )
    csv_file(output / "example-events.csv", events)
    summary = report["summary"]
    observed = report["observed"]
    table_rows = []
    labels = {**POLICIES, **report.get("policy_labels", {})}
    for row in summary:
        delta = row["paired_delta_random_arrival_wait_s"]
        ci = "n/a" if delta["ci95"] is None else f"± {delta['ci95']:.1f}"
        table_rows.append(
            f"<tr><td>{html.escape(labels[row['policy']])}</td>"
            f"<td>{row['cv_h']['mean']:.3f}</td><td>{row['route_mean_cv_h']['mean']:.3f}</td><td>{row['bunched_share']['mean']:.1%}</td>"
            f"<td>{row['mean_hold_s_per_bus']['mean']:.1f}</td>"
            f"<td>{row['random_arrival_wait_s']['mean']:.1f}</td>"
            f"<td>{delta['mean']:+.1f} {ci}</td></tr>"
        )
    days = "".join(
        f"<tr><td>{d['day']}</td><td>{d['observed']}/{d['scheduled']}</td>"
        f"<td>{d['coverage']:.1%}</td><td>{d['reason']}</td></tr>"
        for d in c["days"]
    )
    scenario = report["scenario"]
    settings = [
        ("Service dates", ", ".join(c["kept_days"])),
        ("Replications", len(report["evaluation_seeds"])),
        ("Control stops", ", ".join(report["controls"])),
        ("Capacity", scenario["capacity"]),
        ("Seats (occupancy mapping)", scenario["seats"]),
        ("Minimum alighting share", scenario["alight_probability"]),
        ("Demand scale", scenario["demand_scale"]),
        ("Travel time scale", scenario["travel_scale"]),
        ("Hold limit, seconds", scenario["max_hold_s"]),
    ]
    if report.get("learner"):
        settings.append(("Learner", report["learner"]))
    if training and "selected_episode" in training:
        settings.append(("Selected training episode", training["selected_episode"]))
    settings_rows = "".join(
        f"<tr><td>{label}</td><td>{html.escape(str(value))}</td></tr>"
        for label, value in settings
    )
    charts = build_charts(report, examples, training)
    training_details = ""
    if training:
        training_details = (
            "<details><summary>RL training history</summary>"
            + charts["training_chart"]
            + "</details>"
        )
    values = {
        "playback": render_playback(
            c, examples, report.get("policy_labels"), report.get("policy_descriptions")
        ),
        "plotly_js": get_plotlyjs(),
        "direction_name": "Northbound" if c["direction"] == "0" else "Southbound",
        "observed_cv": f"{observed['cv_h']:.3f}",
        "observed_n": f"{observed['n_headways']}",
        "observed_bunched": f"{observed['bunched_share']:.1%}",
        "comparison_rows": f"{''.join(table_rows)}",
        "coverage_rows": f"{days}",
        "settings_rows": settings_rows,
        "training_details": training_details,
        **charts,
    }
    template = files("sim").joinpath("templates/report.html").read_text()
    content = Template(template).substitute(values)
    (output / "report.html").write_text(content)
    direction = "Northbound" if c["direction"] == "0" else "Southbound"
    (output / "playback.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Silver playback</title>"
        '<body style="margin:0;color:black;background:white;font:14px Arial,sans-serif">'
        '<main style="max-width:1100px;margin:48px auto;padding:0 20px">'
        f'<h1 style="font-size:20px;font-weight:400">13 Silver / {direction}</h1>'
        + values["playback"]
        + "</main></body></html>"
    )
