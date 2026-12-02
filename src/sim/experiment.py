"""Paired Monte Carlo evaluation, independent of CLI and presentation."""

from dataclasses import asdict
from statistics import fmean, stdev

import numpy as np

from sim import validation
from sim.learning import QPolicy
from sim.model import Scenario, simulate


def interval(values):
    mean = fmean(values)
    error = 1.96 * stdev(values) / len(values) ** 0.5 if len(values) > 1 else None
    return {"mean": mean, "ci95": error}


def summarize(rows: list[dict]) -> list[dict]:
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    baseline = {r["seed"]: r for r in rows if r["policy"] == "none"}
    output = []
    for policy in policies:
        subset = [r for r in rows if r["policy"] == policy]
        summary = {"policy": policy, "replications": len(subset)}
        for key in subset[0]:
            if key not in {"policy", "seed"}:
                summary[key] = interval([r[key] for r in subset])
        for key in ("cv_h", "cv2_h", "random_arrival_wait_s", "bunched_share"):
            summary[f"paired_delta_{key}"] = interval(
                [r[key] - baseline[r["seed"]][key] for r in subset]
            )
        output.append(summary)
    return output


def observed_metrics(calibration: dict) -> dict:
    rows = calibration["observed"]
    h = np.asarray([r["observed_s"] for r in rows])
    target = np.asarray([r["scheduled_s"] for r in rows])
    # Do not create spurious overnight headways by differencing concatenated days.
    return {
        "n_headways": len(h),
        "mean_headway_s": float(h.mean()),
        "cv_h": float(h.std() / h.mean()),
        "cv2_h": float((h.std() / h.mean()) ** 2),
        "cv_residual": float((h - target).std() / target.mean()),
        "bunched_share": float(np.mean(h < 0.25 * target)),
        "close_share": float(np.mean(h < 0.5 * target)),
        "gap_share": float(np.mean(h > 1.5 * target)),
        "random_arrival_wait_s": float(np.mean(h * h) / (2 * h.mean())),
    }


def compare(
    calibration: dict,
    scenario: Scenario,
    policies: list[str],
    seeds: list[int],
    controls: tuple[int, ...],
    q_table=None,
    learner_factory=None,
) -> tuple[dict, dict]:
    rows, examples, headways, route_cv, uncontrolled = [], {}, [], [], []
    stops = calibration["stop_ids"]
    for policy in policies:
        for seed in seeds:
            learner = None
            if policy == "rl":
                learner = (
                    learner_factory()
                    if learner_factory
                    else QPolicy(scenario.max_hold_s, table=q_table)
                )
            result = simulate(calibration, scenario, policy, seed, controls, learner)
            rows.append(result.metrics())
            if policy == "none":
                uncontrolled.append(result)
            h, targets = result.iu_headways()
            headways.extend(
                {
                    "policy": policy,
                    "seed": seed,
                    "headway_s": float(x),
                    "scheduled_s": float(t),
                }
                for x, t in zip(h, targets)
            )
            route_cv.extend(
                {
                    "policy": policy,
                    "seed": seed,
                    "stop_index": n,
                    "stop_id": stops[n],
                    "cv_h": cv,
                }
                for n, cv in enumerate(result.stop_cvs(), 1)
            )
            if seed == seeds[0]:
                examples[policy] = result
    report = {
        "schema_version": 1,
        "scenario": asdict(scenario),
        "controls": [calibration["stop_ids"][i] for i in controls],
        "evaluation_seeds": seeds,
        "observed": observed_metrics(calibration),
        "validation": validation.summary(
            calibration, route_cv, validation.simulated_feedback(uncontrolled)
        )
        if uncontrolled and "observed_profile" in calibration
        else None,
        "summary": summarize(rows),
        "replications": rows,
        "iu_headways": headways,
        "route_cv": route_cv,
        "calibration": calibration,
    }
    return report, examples
