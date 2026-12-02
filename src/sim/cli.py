"""Thin CLI: calibration -> training (optional) -> paired experiment -> exports."""

import argparse
import hashlib
import json
import platform
import sys
import time
import webbrowser
from dataclasses import fields
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

from analysis.data import ROOT
from sim import learning
from sim.calibrate import calibration
from sim.experiment import compare
from sim.model import Scenario
from sim.policies import POLICIES
from sim.report import write_report


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    ap = argparse.ArgumentParser(
        description="Silver bunching lab: observed service, simulation, holding and RL."
    )
    commands = ap.add_subparsers(dest="command")
    for command in ("compare", "train"):
        sub = commands.add_parser(
            command,
            help="compare every policy"
            if command == "compare"
            else "train a holding policy",
        )
        sub.add_argument(
            "--direction",
            choices=("0", "1"),
            default="0",
            help="0 northbound (default), 1 southbound",
        )
        sub.add_argument("--start-hour", type=int, default=8)
        sub.add_argument("--end-hour", type=int, default=17)
        sub.add_argument("--min-coverage", type=float, default=0.9)
        sub.add_argument(
            "--refresh", action="store_true", help="rebuild calibration cache"
        )
        sub.add_argument(
            "--controls",
            help="comma-separated stop IDs; default Illini Union and three stops downstream",
        )
        sub.add_argument("--output", type=Path, default=ROOT / "output" / "silver")
        sub.add_argument(
            "--rl-model",
            type=Path,
            help="saved model path; defaults to a separate file for each learner",
        )
        sub.add_argument("--episodes", type=positive_int, default=200)
        sub.add_argument(
            "--learner",
            choices=tuple(learning.MODEL_KINDS),
            default="legacy",
            help="original Q-table (default), stop-aware table, or optional CPU neural policy",
        )
        sub.add_argument("--seed", type=int, default=42)
        for field in fields(Scenario):
            sub.add_argument(
                "--" + field.name.replace("_", "-"),
                type=int if field.name in {"capacity", "seats"} else float,
                default=field.default,
            )
        if command == "compare":
            sub.add_argument(
                "--policies", nargs="+", default=["all"], choices=["all", *POLICIES]
            )
            sub.add_argument("--replications", type=positive_int, default=30)
            sub.add_argument(
                "--open", action="store_true", help="open the completed offline report"
            )
            sub.add_argument(
                "--play", action="store_true", help="open the lightweight bus playback"
            )
    figures = commands.add_parser(
        "figures", help="write print-ready report figures from a compare run"
    )
    figures.add_argument(
        "--input",
        type=Path,
        default=ROOT / "output" / "silver",
        help="compare output directory (default output/silver)",
    )
    figures.add_argument(
        "--output",
        type=Path,
        default=ROOT / "report" / "figs",
        help="figure directory (default report/figs)",
    )
    figures.add_argument(
        "--format", nargs="+", default=["pdf", "svg"], choices=["pdf", "png", "svg"]
    )
    figures.add_argument(
        "--trajectories",
        nargs="+",
        default=["none", "headway", "berrebi"],
        help="policies for the time-space panels",
    )
    figures.add_argument(
        "--window",
        nargs="+",
        type=float,
        default=[2],
        metavar="H",
        help="time-space window: START_H END_H in local hours, or one width in hours "
        "placed where no control bunches most (default 2)",
    )
    commands.add_parser("methods", help="list available methods")
    serve = commands.add_parser(
        "serve", help="preview an existing report on 0.0.0.0:8080"
    )
    serve.add_argument("--directory", type=Path, default=ROOT / "output" / "silver")
    return ap


def control_points(c: dict, value: str | None):
    if value:
        names = [s.strip() for s in value.split(",")]
        unknown = set(names) - set(c["stop_ids"])
        if unknown:
            raise ValueError(f"unknown control stops: {', '.join(sorted(unknown))}")
        indices = tuple(sorted({c["stop_ids"].index(s) for s in names}))
    else:
        iu = c["iu_index"]
        indices = tuple(sorted({iu, min(iu + 3, len(c["stop_ids"]) - 2)}))
    if not indices or any(n == 0 or n == len(c["stop_ids"]) - 1 for n in indices):
        raise ValueError("choose at least one interior control stop")
    return indices


def main():
    ap = parser()
    argv = sys.argv[1:] or ["compare"]
    args = ap.parse_args(argv)
    if args.command == "methods":
        for key, label in POLICIES.items():
            print(f"{key:23} {label}")
        return
    if args.command == "figures":
        from sim.figures import build

        if not (args.input / "results.json").exists():
            ap.error(f"{args.input / 'results.json'} is missing; run uv run sim first")
        try:
            paths = build(
                args.input,
                args.output,
                args.format,
                args.trajectories,
                tuple(args.window) if len(args.window) == 2 else args.window[0],
            )
        except (ValueError, FileNotFoundError, KeyError) as error:
            ap.error(f"{error}; rerun uv run sim compare to refresh the exports")
        for path in paths:
            print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
        return
    if args.command == "serve":
        if not (args.directory / "report.html").exists():
            ap.error("report.html is missing; run uv run sim first")
        handler = partial(
            SimpleHTTPRequestHandler, directory=str(args.directory.resolve())
        )
        try:
            with ThreadingHTTPServer(("0.0.0.0", 8080), handler) as server:
                print("Preview: http://localhost:8080/report.html", flush=True)
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        except OSError as error:
            ap.error(f"could not serve on 0.0.0.0:8080: {error}")
        return
    started = time.perf_counter()
    try:
        if not 0 <= args.start_hour < args.end_hour <= 24:
            raise ValueError("hours must satisfy 0 <= start < end <= 24")
        if not 0 < args.min_coverage <= 1:
            raise ValueError("min coverage must be in (0,1]")
        if args.seed < 0:
            raise ValueError("seed must be nonnegative")
        scenario = Scenario(**{f.name: getattr(args, f.name) for f in fields(Scenario)})
        print("Loading newest snapshot and calibration…", flush=True)
        c = calibration(
            args.direction,
            scenario,
            args.start_hour,
            args.end_hour,
            args.min_coverage,
            args.refresh,
        )
        print(
            f"Snapshot: {c['snapshot']} | weekdays: {', '.join(c['kept_days'])}",
            flush=True,
        )
        controls = control_points(c, args.controls)
        model_name = {
            "legacy": "rl-policy.json",
            "contextual": "rl-contextual.json",
            "neural": "rl-neural.json",
        }[args.learner]
        path = args.rl_model or args.output / model_name
        model = None
        policies = (
            list(POLICIES)
            if args.command == "train" or "all" in args.policies
            else list(dict.fromkeys(["none", *args.policies]))
        )
        if (
            args.command == "compare"
            and set(policies) & {"hybrid-1", "hybrid-2"}
            and c["iu_index"] not in controls
        ):
            raise ValueError("hybrid policies require Illini Union in --controls")
        if args.command == "train" or ("rl" in policies and not path.exists()):
            print(
                f"Training {args.learner} holding policy: {args.episodes} episodes…",
                flush=True,
            )
            model = learning.train(
                c, scenario, controls, path, args.episodes, args.seed, args.learner
            )
            print(f"Saved: {path}", flush=True)
            if "selected_episode" in model:
                print(
                    f"Validation selected episode {model['selected_episode']}",
                    flush=True,
                )
                if model["selected_episode"] == 0:
                    initial = (
                        "untrained network"
                        if args.learner == "neural"
                        else "analytical prior"
                    )
                    print(
                        f"Selected the {initial}; learned updates did not improve validation cost.",
                        flush=True,
                    )
        if args.command == "train":
            print(f"Finished in {time.perf_counter() - started:.2f}s")
            return
        seeds = [args.seed + i for i in range(args.replications)]
        learner_factory = None
        if "rl" in policies:
            agent, model = learning.load(
                path, c, scenario, controls, seeds, args.learner
            )
            learner_factory = agent.evaluation_copy
        print(
            f"Evaluating {len(policies)} policies × {len(seeds)} paired replications…",
            flush=True,
        )
        evaluation_start = time.perf_counter()
        report, examples = compare(
            c, scenario, policies, seeds, controls, learner_factory=learner_factory
        )
        report["learner"] = args.learner if "rl" in policies else None
        if model:
            label = "Learned holding (original Q-table)"
            if args.learner == "contextual":
                label = "Learned holding (stop-aware)"
                if model.get("selected_episode") == 0:
                    label = "Spacing prior (learning not selected)"
            elif args.learner == "neural":
                label = "Neural holding"
                if model.get("selected_episode") == 0:
                    label = "Untrained neural policy (learning not selected)"
            report["policy_labels"] = {"rl": label}
            if args.learner == "contextual":
                description = "Use stop, time, load and gaps to choose a hold; unseen states use a spacing-cost rule."
                if model.get("selected_episode") == 0:
                    description = "Balance predicted gaps against onboard holding cost. Learned corrections were not selected."
                report["policy_descriptions"] = {"rl": description}
            elif args.learner == "neural":
                report["policy_descriptions"] = {
                    "rl": "A small neural network chooses a hold from gaps, load, stop, time and timetable information."
                }
                if model.get("selected_episode") == 0:
                    report["policy_descriptions"]["rl"] = (
                        "Validation selected the initial network; training did not improve its selection cost."
                    )
        report["runtime"] = {
            "evaluation_s": time.perf_counter() - evaluation_start,
            "calibration_and_training_s": evaluation_start - started,
        }
        source = hashlib.sha256()
        for file in sorted(Path(__file__).parent.glob("*.py")):
            source.update(file.name.encode())
            source.update(file.read_bytes())
        report["source_sha256"] = source.hexdigest()
        report["software"] = {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "plotly": version("plotly"),
        }
        report["rl_training"] = (
            {k: v for k, v in model.items() if k not in {"q", "weights"}}
            if model
            else None
        )
        if args.learner == "neural" and model:
            report["software"]["torch"] = version("torch")
        write_report(args.output, report, examples, model)
        print(f"{'Policy':25} {'CV':>7} {'Bunched':>9} {'Hold/bus':>10} {'Wait Δ':>9}")
        for row in report["summary"]:
            print(
                f"{row['policy']:25} {row['cv_h']['mean']:7.3f} {row['bunched_share']['mean']:8.1%} "
                f"{row['mean_hold_s_per_bus']['mean']:9.1f}s {row['paired_delta_random_arrival_wait_s']['mean']:+8.1f}s"
            )
        if report["validation"]:
            v = report["validation"]
            fo, fs = v["feedback_observed"], v["feedback_simulated"]
            print(
                f"\nValidation, no control vs observed along the route: CV² RMSE {v['cv2_rmse']:.3f}, "
                f"bias {v['cv2_bias']:+.3f}; dwell feedback slope {fs['slope']:+.4f} "
                f"(observed {fo['slope']:+.4f} ± {fo['ci95']:.4f})"
            )
        print(f"\nReport: {(args.output / 'report.html').resolve()}")
        print(
            f"Evaluation: {report['runtime']['evaluation_s']:.2f}s; total: {time.perf_counter() - started:.2f}s"
        )
        if args.open or args.play:
            filename = "playback.html" if args.play else "report.html"
            webbrowser.open((args.output / filename).resolve().as_uri())
    except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        ap.error(str(error))
