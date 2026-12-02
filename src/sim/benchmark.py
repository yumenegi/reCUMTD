"""Reproducible multi-seed RL benchmark. Sync data before running.

uv run python -m sim.benchmark --episodes 500 --replications 50
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from sim import learning
from sim.calibrate import calibration
from sim.cli import control_points, positive_int
from sim.contextual import ContextualPolicy
from sim.experiment import interval
from sim.model import Scenario, simulate
from sim.report import csv_file
from sim.seeds import split_seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=positive_int, default=500)
    ap.add_argument("--replications", type=positive_int, default=50)
    ap.add_argument("--training-seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument(
        "--learners",
        choices=tuple(learning.MODEL_KINDS),
        nargs="+",
        default=["legacy", "contextual"],
    )
    ap.add_argument("--evaluation-seed", type=int, default=50_000)
    ap.add_argument("--directions", choices=("0", "1"), nargs="+", default=["0", "1"])
    ap.add_argument("--output", type=Path, default=Path("output/rl-benchmark"))
    args = ap.parse_args()
    if min([args.evaluation_seed, *args.training_seeds]) < 0:
        ap.error("seeds must be nonnegative")
    if len(set(args.training_seeds)) != len(args.training_seeds):
        ap.error("training seeds must be unique")
    scenario = Scenario()
    evaluation_seeds = list(
        range(args.evaluation_seed, args.evaluation_seed + args.replications)
    )
    rows, models, sources = [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for direction in args.directions:
        c = calibration(direction, scenario)
        controls = control_points(c, None)
        sources.append(
            {
                "direction": direction,
                "snapshot": c["snapshot"],
                "snapshot_sha256": c["snapshot_sha256"],
                "gtfs": c["gtfs"],
                "dataset_commit": c["dataset_commit"],
                "days": c["kept_days"],
                "calibration_signature": c["signature"],
                "controls": [c["stop_ids"][i] for i in controls],
            }
        )

        def evaluate(
            method,
            policy,
            factory=None,
            training_seed=None,
            c=c,
            controls=controls,
            direction=direction,
        ):
            for seed in evaluation_seeds:
                agent = factory() if factory else None
                result = simulate(c, scenario, policy, seed, controls, agent)
                rows.append(
                    {
                        "direction": direction,
                        "method": method,
                        "training_seed": training_seed,
                        **result.metrics(),
                    }
                )

        for policy in ("none", "daganzo-pilachowski", "hybrid-2"):
            evaluate(policy, policy)
        evaluate(
            "analytical-prior", "rl", lambda: ContextualPolicy(scenario.max_hold_s)
        )
        for training_seed in args.training_seeds:
            for kind in args.learners:
                # Reject leakage before spending time training.
                train_ids, validation_ids = split_seeds(training_seed, args.episodes)
                excluded = set(train_ids) | set(validation_ids)
                if excluded.intersection(evaluation_seeds):
                    ap.error("evaluation seeds overlap training/validation seeds")
                path = args.output / direction / f"{kind}-{training_seed}.json"
                training_start = time.perf_counter()
                model = learning.train(
                    c, scenario, controls, path, args.episodes, training_seed, kind
                )
                training_seconds = time.perf_counter() - training_start
                agent, _ = learning.load(
                    path, c, scenario, controls, evaluation_seeds, kind
                )
                evaluation_start = time.perf_counter()
                evaluate(kind, "rl", agent.evaluation_copy, training_seed)
                evaluation_seconds = time.perf_counter() - evaluation_start
                model_record = {
                    "direction": direction,
                    "learner": kind,
                    "training_seed": training_seed,
                    "path": str(path),
                    "selected_episode": model.get("selected_episode"),
                    "kind": model["kind"],
                    "fingerprint": model["fingerprint"],
                    "training_s": training_seconds,
                    "evaluation_s": evaluation_seconds,
                }
                models.append(model_record)
                print(
                    f"dir {direction}: {kind} seed {training_seed}; selected {model_record['selected_episode']}; train {training_seconds:.2f}s, eval {evaluation_seconds:.2f}s",
                    flush=True,
                )
    summaries = []
    for direction, method, training_seed in dict.fromkeys(
        (r["direction"], r["method"], r["training_seed"]) for r in rows
    ):
        subset = [
            r
            for r in rows
            if (r["direction"], r["method"], r["training_seed"])
            == (direction, method, training_seed)
        ]
        summary = {
            "direction": direction,
            "method": method,
            "training_seed": training_seed,
        }
        for metric in (
            "cv_h",
            "bunched_share",
            "mean_hold_s_per_bus",
            "random_arrival_wait_s",
        ):
            summary[metric] = interval([r[metric] for r in subset])
        summaries.append(summary)
    payload = {
        "scenario": asdict(scenario),
        "episodes": args.episodes,
        "training_seeds": args.training_seeds,
        "evaluation_seeds": evaluation_seeds,
        "sources": sources,
        "models": models,
        "summary": summaries,
        "replications": rows,
    }
    (args.output / "results.json").write_text(json.dumps(payload, indent=2))
    csv_file(args.output / "replications.csv", rows)
    for direction in args.directions:
        for method in dict.fromkeys(r["method"] for r in summaries):
            subset = [
                r
                for r in summaries
                if r["direction"] == direction and r["method"] == method
            ]
            cv = [r["cv_h"]["mean"] for r in subset]
            wait = [r["random_arrival_wait_s"]["mean"] for r in subset]
            holding = [r["mean_hold_s_per_bus"]["mean"] for r in subset]
            print(
                f"dir {direction} {method:24} CV={fmean(cv):.3f} wait={fmean(wait):.1f}s hold={fmean(holding):.1f}s"
            )
    print(f"Saved {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
