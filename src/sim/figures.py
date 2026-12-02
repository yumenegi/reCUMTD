"""Static, print-ready figures and a LaTeX table built from a `sim compare` run.

Reads the exports in a run directory (results.json, replications.csv,
iu-headways.csv, route-cv.csv, example-events.csv) and never re-simulates, so a
figure always matches the run whose provenance results.json records.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

from sim.experiment import interval

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
ZONE = "#f1f1f1"
CONTEXT = "#cfcfcf"
# Diverging headway classes: warm for too close, cool for too far. Hues not used
# for method families; validated all-pairs on white.
SHORT_DARK = "#a8401a"
SHORT_LIGHT = "#f47230"
LONG = "#6a4ce2"

# Berrebi et al. (2018) group the closed-form rules by the information they use;
# color carries that family, marker shape the method within it. The four family
# hues pass the all-pairs CVD and normal-vision checks on a white surface.
FAMILIES = {
    "baseline": ("No control", "#666666"),
    "schedule": ("Schedule-based", "#f2a600"),
    "headway": ("Headway-based", "#257de0"),
    "prediction": ("Prediction-based", "#008a17"),
    "learning": ("Learning-based", "#ec4647"),
}
METHODS = {
    "none": ("No control", "baseline", "X"),
    "schedule": ("Naive schedule", "schedule", "o"),
    "xuan": ("Xuan et al.", "schedule", "s"),
    "headway": ("Naive headway", "headway", "o"),
    "daganzo": ("Daganzo", "headway", "s"),
    "bartholdi": ("Bartholdi–Eisenstein", "prediction", "o"),
    "daganzo-pilachowski": ("Daganzo–Pilachowski", "prediction", "s"),
    "berrebi": ("Berrebi et al.", "prediction", "D"),
    "hybrid-1": ("Hybrid 1 (B–E + D–P)", "prediction", "^"),
    "hybrid-2": ("Hybrid 2 (Berrebi + D–P)", "prediction", "v"),
    "rl": ("Q-learning", "learning", "*"),
}
SHORT = {
    "none": "No control",
    "schedule": "Schedule",
    "xuan": "Xuan",
    "headway": "Headway",
    "daganzo": "Daganzo",
    "bartholdi": "B–E",
    "daganzo-pilachowski": "D–P",
    "berrebi": "Berrebi",
    "hybrid-1": "Hybrid 1",
    "hybrid-2": "Hybrid 2",
    "rl": "Q-learning",
}

# IEEE two-column widths in inches.
SINGLE = 3.5
DOUBLE = 7.16


def color(policy: str) -> str:
    return FAMILIES[METHODS[policy][1]][1]


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.2,
            "legend.frameon": False,
            # TrueType embedding: IEEE PDF eXpress rejects Type 3 fonts.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # Stable SVG element ids, so unchanged figures produce identical files.
            "svg.hashsalt": "sim-figures",
        }
    )


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load(run: Path) -> dict:
    report = json.loads((run / "results.json").read_text())
    present = {r["policy"] for r in report["summary"]}
    return {
        "report": report,
        "policies": [p for p in METHODS if p in present],
        "summary": {r["policy"]: r for r in report["summary"]},
        "replications": read_csv(run / "replications.csv"),
        "headways": read_csv(run / "iu-headways.csv"),
        "route": read_csv(run / "route-cv.csv"),
        "events": read_csv(run / "example-events.csv"),
    }


def provenance(report: dict) -> str:
    c = report["calibration"]
    seeds = report["evaluation_seeds"]
    return (
        f"snapshot {c['snapshot']} (sha256 {c['snapshot_sha256'][:12]}), "
        f"direction {c['direction']}, days {', '.join(c['kept_days'])}, "
        f"{len(seeds)} paired replications (seeds {seeds[0]}-{seeds[-1]}), "
        f"controls {', '.join(report['controls'])}, source {report['source_sha256'][:12]}"
    )


def save(fig, out: Path, name: str, formats: list[str], meta: str) -> list[Path]:
    paths = []
    for fmt in formats:
        path = out / f"{name}.{fmt}"
        # No timestamps: regenerating an unchanged figure gives a byte-identical file.
        metadata = {
            "pdf": {"Subject": meta, "CreationDate": None},
            "svg": {"Description": meta, "Date": None},
        }.get(fmt, {"Description": meta})
        fig.savefig(path, dpi=300, metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths


def short_stop(name: str) -> str:
    return name.split(" (")[0]


# Label spots tried nearest first: 8 directions at growing distances (points).
LABEL_SPOTS = [
    (
        r * dx,
        r * dy,
        {1: "left", 0: "center", -1: "right"}[dx],
        {1: "bottom", 0: "center", -1: "top"}[dy],
    )
    for r in (6, 11, 17)
    for dx, dy in ((1, 0), (0, 1), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
]


def place_labels(
    fig, ax, items: list[tuple[str, tuple[float, float]]], obstacles: list
) -> None:
    """Greedy direct labels: the nearest spot clear of markers, bars, legend and
    earlier labels; if none is clear, the spot with the least overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    taken = list(obstacles)
    legend = ax.get_legend()
    if legend is not None:
        taken.append(legend.get_window_extent(renderer))

    def overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return w * h if w > 0 and h > 0 else 0.0

    for text, xy in items:
        best = None
        for dx, dy, ha, va in LABEL_SPOTS:
            far = abs(dx) > 6 or abs(dy) > 6
            label = ax.annotate(
                text,
                xy,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.5,
                color=INK,
                arrowprops={
                    "arrowstyle": "-",
                    "color": MUTED,
                    "lw": 0.5,
                    "shrinkA": 1,
                    "shrinkB": 4,
                }
                if far
                else None,
            )
            box = label.get_window_extent(renderer).padded(1.5)
            outside = (
                box.x0 < frame.x0
                or box.x1 > frame.x1
                or box.y0 < frame.y0
                or box.y1 > frame.y1
            )
            cost = sum(overlap(box, b) for b in taken) + (1e6 if outside else 0)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, label, box)
            else:
                label.remove()
            if cost == 0:
                break
        taken.append(best[2])


def close_pairs(
    iu_dep: np.ndarray, target: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """Departure times at IU of buses closer than threshold·H to their leader."""
    h = np.diff(iu_dep)
    return iu_dep[1:][h < threshold * target[1:]]


def busiest_window(
    times: np.ndarray, hours: float, span: tuple[float, float]
) -> tuple[float, float]:
    """Start the window on the close pair that puts the most close pairs inside it."""
    if len(times) == 0:
        return span[0], span[0] + hours
    starts = np.clip(times / 3600 - 0.25, span[0], span[1] - hours)
    counts = [np.sum((times / 3600 >= s) & (times / 3600 <= s + hours)) for s in starts]
    start = float(np.floor(starts[int(np.argmax(counts))] * 4) / 4)
    return start, start + hours


def ranked(d: dict) -> list[str]:
    """Controlled methods from most to least regular at IU, then no control.

    Every per-method chart uses this one order so rows line up across figures.
    """
    summary = d["summary"]
    methods = sorted(
        (p for p in d["policies"] if p != "none"),
        key=lambda p: summary[p]["cv2_h"]["mean"],
    )
    return [*methods, "none"]


def method_axes(d: dict, order: list[str], extra_rows: int = 0):
    height = 0.24 * (len(order) + extra_rows) + 0.85
    fig, ax = plt.subplots(figsize=(SINGLE, height))
    ax.set_yticks(range(len(order)), [METHODS[p][0] for p in order])
    ax.set_ylim(len(order) - 0.5, -0.5 - extra_rows)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    for label, p in zip(ax.get_yticklabels(), order):
        label.set_color(INK if p == "none" else MUTED)
    return fig, ax


def legend_above(fig, ax, policies, extra=()):
    present = {METHODS[p][1] for p in policies}
    families = [
        f for f in ("schedule", "headway", "prediction", "learning") if f in present
    ]
    handles = [
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=FAMILIES[f][1],
            markersize=6,
            label=FAMILIES[f][0],
        )
        for f in families
    ]
    ax.legend(
        handles=[*handles, *extra],
        ncols=3,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        handletextpad=0.2,
        columnspacing=0.9,
        borderaxespad=0.3,
    )


def method_bars(
    d: dict,
    key: str,
    xlabel: str,
    scale: float = 1,
    digits: int = 3,
    unit: str = "",
    observed: float | None = None,
    include_none: bool = True,
) -> plt.Figure:
    """One metric, one horizontal bar per method, 95% CI whiskers.

    Values sit in a column right of the plot so they never collide with bars,
    whiskers or reference lines.
    """
    summary = d["summary"]
    order = [p for p in ranked(d) if include_none or p != "none"]
    fig, ax = method_axes(d, order)
    values = [summary[p][key]["mean"] * scale for p in order]
    errors = [(summary[p][key]["ci95"] or 0) * scale for p in order]
    for i, (p, v, e) in enumerate(zip(order, values, errors)):
        ax.barh(i, v, height=0.66, color=color(p), zorder=2)
        if e:
            ax.errorbar(
                v,
                i,
                xerr=e,
                fmt="none",
                ecolor=INK,
                elinewidth=0.8,
                capsize=2,
                zorder=3,
            )
        ax.annotate(
            f"{v:.{digits}f}{unit}",
            (1, i),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.5,
            color=INK,
            annotation_clip=False,
        )
    extra = []
    if observed is not None:
        ax.axvline(observed * scale, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        extra.append(
            Line2D([], [], color=INK, lw=0.9, ls=(0, (1, 1.5)), label="Observed")
        )
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    low = min(0, min(v - e for v, e in zip(values, errors)))
    high = max(0, max(v + e for v, e in zip(values, errors)), (observed or 0) * scale)
    pad = 0.06 * (high - low)
    ax.set_xlim(low - (pad if low < 0 else 0), high + (pad if high > 0 else 0))
    ax.set_xlabel(xlabel)
    legend_above(fig, ax, order, extra)
    fig.tight_layout()
    return fig


def off_target(d: dict) -> plt.Figure:
    """Share of IU headways too short (left) or too long (right), per method."""
    summary = d["summary"]
    observed = d["report"]["observed"]
    order = ranked(d)
    rows = [
        ("Observed (GTFS-RT)", observed, None),
        *((METHODS[p][0], summary[p], p) for p in order),
    ]
    y = [-1.4, *range(len(order))]
    fig, ax = plt.subplots(figsize=(SINGLE, 0.24 * (len(rows) + 1.4) + 1.0))

    def value(row, key):
        v = row[key]
        return (v["mean"] if isinstance(v, dict) else v) * 100

    for (label, row, p), yy in zip(rows, y):
        bunched, close, gap = (
            value(row, k) for k in ("bunched_share", "close_share", "gap_share")
        )
        ax.barh(yy, -bunched, height=0.66, color=SHORT_DARK, zorder=2)
        ax.barh(
            yy,
            -(close - bunched),
            left=-bunched,
            height=0.66,
            color=SHORT_LIGHT,
            zorder=2,
        )
        ax.barh(yy, gap, height=0.66, color=LONG, zorder=2)
        ax.text(
            -close - 0.4,
            yy,
            f"{close:.1f}",
            ha="right",
            va="center",
            fontsize=7,
            color=INK,
        )
        ax.text(
            gap + 0.4, yy, f"{gap:.1f}", ha="left", va="center", fontsize=7, color=INK
        )
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows])
    for label, (_, _, p) in zip(ax.get_yticklabels(), rows):
        label.set_color(INK if p in (None, "none") else MUTED)
    ax.set_ylim(len(order) - 0.5, -2.1)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    limit = (
        max(max(value(r, "close_share"), value(r, "gap_share")) for _, r, _ in rows)
        * 1.3
    )
    limit = max(limit, 1.0)
    ax.set_xlim(-limit, limit)
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):.0f}%")
    ax.set_xlabel("Share of headways at Illini Union")
    ax.text(
        0.48,
        1.01,
        "← too close",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )
    ax.text(
        0.52,
        1.01,
        "too far apart →",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
    )
    ax.legend(
        handles=[
            Patch(color=SHORT_DARK, label="Bunched, h < 0.25H"),
            Patch(color=SHORT_LIGHT, label="Close, 0.25–0.5H"),
            Patch(color=LONG, label="Gap, h > 1.5H"),
        ],
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.4, -0.13),
        handlelength=1,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    fig.tight_layout()
    return fig


def tradeoff_by_family(d: dict) -> plt.Figure:
    """Regularity vs. holding, one panel per family; other methods stay grey for context."""
    summary = d["summary"]
    points = {
        p: (summary[p]["mean_hold_s_per_bus"]["mean"], summary[p]["cv2_h"]["mean"])
        for p in d["policies"]
    }
    families = [
        f
        for f in ("schedule", "headway", "prediction", "learning")
        if any(METHODS[p][1] == f for p in d["policies"])
    ]
    cols = 2
    rows = -(-len(families) // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(DOUBLE, 2.35 * rows), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()
    observed = d["report"]["observed"]["cv2_h"]
    xmax = max(x for x, _ in points.values()) * 1.12 + 10
    ymax = max(max(y for _, y in points.values()), observed) * 1.15
    for ax, family in zip(axes, families):
        ax.set_xlim(-12, xmax)
        ax.set_ylim(0, ymax)
        ax.axhline(observed, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=0)
        ax.text(
            xmax,
            observed,
            "Observed ",
            ha="right",
            va="bottom",
            fontsize=7,
            color=MUTED,
        )
        members = [p for p in d["policies"] if METHODS[p][1] == family]
        for p, (x, yv) in points.items():
            if p not in members and p != "none":
                ax.plot(x, yv, marker="o", ls="", color=CONTEXT, ms=5, zorder=1)
        x0, y0 = points["none"]
        ax.plot(x0, y0, marker="X", ls="", color=MUTED, ms=7, zorder=2)
        obstacles = []
        for p in members:
            x, yv = points[p]
            ex = summary[p]["mean_hold_s_per_bus"]["ci95"] or 0
            ey = summary[p]["cv2_h"]["ci95"] or 0
            ax.errorbar(
                x,
                yv,
                xerr=ex,
                yerr=ey,
                fmt=METHODS[p][2],
                color=color(p),
                ms=8 if METHODS[p][2] == "*" else 6.5,
                elinewidth=0.9,
                capsize=2,
                markeredgecolor="white",
                markeredgewidth=0.5,
                zorder=3,
            )
        ax.set_title(FAMILIES[family][0], loc="left", fontsize=9)
        ax.grid(True)
    for ax in axes[len(families) :]:
        ax.set_visible(False)
    for ax in axes[(rows - 1) * cols :]:
        ax.set_xlabel("Holding added per bus trip (s)")
    for ax in axes[::cols]:
        ax.set_ylabel("Headway CV² at Illini Union")
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    for ax, family in zip(axes, families):
        members = [p for p in d["policies"] if METHODS[p][1] == family]
        fig.canvas.draw()
        to_px = ax.transData.transform
        pad = 5 * fig.dpi / 72
        obstacles = []
        for p, (x, yv) in points.items():
            cx, cy = to_px((x, yv))
            obstacles.append(Bbox([[cx - pad, cy - pad], [cx + pad, cy + pad]]))
            if p in members:
                ex = summary[p]["mean_hold_s_per_bus"]["ci95"] or 0
                ey = summary[p]["cv2_h"]["ci95"] or 0
                (bx0, by0), (bx1, by1) = (
                    to_px((x - ex, yv - ey)),
                    to_px((x + ex, yv + ey)),
                )
                obstacles.append(Bbox([[cx - 1, by0], [cx + 1, by1]]))
                obstacles.append(Bbox([[bx0, cy - 1], [bx1, cy + 1]]))
        items = [(SHORT[p], points[p]) for p in members] + [
            ("No control", points["none"])
        ]
        place_labels(fig, ax, items, obstacles)
    return fig


def route_series(d: dict) -> tuple[list[int], dict]:
    by = defaultdict(lambda: defaultdict(list))
    for r in d["route"]:
        by[r["policy"]][int(r["stop_index"])].append(float(r["cv_h"]) ** 2)
    stops = sorted(by["none"])
    out = {}
    for p, values in by.items():
        stats = [interval(values[n]) for n in stops]
        out[p] = (
            np.array([s["mean"] for s in stats]),
            np.array([s["ci95"] or 0 for s in stats]),
        )
    return stops, out


def end_labels(
    ax, x: float, items: list[tuple[str, float, str]], min_gap_pt: float = 9
):
    """Direct labels right of the last point, nudged apart vertically."""
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    from_px = ax.transData.inverted().transform
    gap = min_gap_pt * fig.dpi / 72
    placed = sorted(((to_px((x, y))[1], text, c) for text, y, c in items), reverse=True)
    ys = [placed[0][0]]
    for py, _, _ in placed[1:]:
        ys.append(min(py, ys[-1] - gap))
    px = to_px((x, 0))[0]
    for (_, text, c), py in zip(placed, ys):
        ax.annotate(
            text,
            from_px((px, py)),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.5,
            color=c,
            annotation_clip=False,
        )


def control_marks(ax, d: dict):
    c = d["report"]["calibration"]
    controls = [c["stop_ids"].index(s) for s in d["report"]["controls"]]
    names = [
        short_stop(c["stop_names"][n]).replace("Springfield & ", "Spfld & ")
        for n in controls
    ]
    for i, (n, name) in enumerate(zip(controls, names)):
        ax.axvline(n, color=AXIS, lw=0.8, zorder=0)
        ax.text(
            n + (-0.15 if i == 0 else 0.15),
            1.0,
            name,
            transform=ax.get_xaxis_transform(),
            ha="right" if i == 0 else "left",
            va="bottom",
            fontsize=7,
            color=MUTED,
        )


def route_chart(d: dict, members: list[str], styles: dict | None = None) -> plt.Figure:
    """CV² along the route: no control vs. a few methods, labelled at the line ends."""
    c = d["report"]["calibration"]
    stops, series = route_series(d)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.25))
    dashes = [(), (0, (4, 1.6)), (0, (1.2, 1.2))]
    base, base_ci = series["none"]
    ax.fill_between(
        stops, base - base_ci, base + base_ci, color=MUTED, alpha=0.15, lw=0
    )
    ax.plot(stops, base, color=MUTED, lw=1.5, ls=(0, (3, 1.5)))
    labels = [("No control", base[-1], MUTED)]
    for i, p in enumerate(members):
        mean, ci = series[p]
        style_ = (styles or {}).get(p, dashes[i % len(dashes)])
        ax.fill_between(stops, mean - ci, mean + ci, color=color(p), alpha=0.15, lw=0)
        ax.plot(stops, mean, color=color(p), lw=1.7, ls=style_ if style_ else "-")
        labels.append((SHORT[p], mean[-1], color(p)))
    control_marks(ax, d)
    top = max(series[p][0].max() + series[p][1].max() for p in ["none", *members])
    ax.set_ylim(0, top * 1.12)
    ax.set_xlim(stops[0] - 0.3, stops[-1] + 0.3)
    first, last = (short_stop(c["stop_names"][i]) for i in (stops[0], stops[-1]))
    ax.set_xticks([stops[0], stops[-1]], [first, last])
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.set_xlabel("Stops in travel order")
    ax.set_ylabel("Headway CV²")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    end_labels(ax, stops[-1], labels)
    return fig


def trajectory(d: dict, p: str, window: tuple[float, float]) -> plt.Figure:
    """Time–space diagram for one method on the first evaluation seed."""
    c = d["report"]["calibration"]
    iu = c["iu_index"]
    target = np.diff(np.asarray(c["schedule"], dtype=float)[:, iu], prepend=np.nan)
    target[0] = target[1]
    buses = defaultdict(list)
    for r in d["events"]:
        if r["policy"] == p:
            buses[int(r["bus"])].append(r)
    lo, hi = window[0] * 3600, window[1] * 3600
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.1))
    for rows in buses.values():
        arr = np.array([float(r["arrival_s"]) for r in rows])
        dep = np.array([float(r["departure_s"]) for r in rows])
        if dep[-1] < lo or arr[0] > hi:
            continue
        t = np.column_stack([arr, dep]).ravel() / 3600
        ax.plot(t, np.repeat(np.arange(len(rows)), 2), color=INK, lw=0.9)
        for n, r in enumerate(rows):
            hold = float(r["hold_s"])
            if hold > 0:
                ax.plot(
                    [(dep[n] - hold) / 3600, dep[n] / 3600],
                    [n, n],
                    color=color(p),
                    lw=4.5,
                    solid_capstyle="butt",
                    zorder=3,
                )
    departures = np.array([float(buses[m][iu]["departure_s"]) for m in sorted(buses)])
    close = close_pairs(departures, target)
    close = close[(close >= lo) & (close <= hi)]
    ax.plot(
        close / 3600,
        [iu] * len(close),
        ls="",
        marker="o",
        mfc="none",
        mec=SHORT_DARK,
        ms=9,
        mew=1.4,
        zorder=4,
    )
    ax.axhline(iu, color=AXIS, lw=0.8, zorder=0)
    ax.set_xlim(window)
    ax.xaxis.set_major_formatter(lambda x, _: f"{int(x):02d}:{round(x % 1 * 60):02d}")
    ax.set_xlabel("Local time")
    ticks = [0, iu, len(c["stop_ids"]) - 1]
    ax.set_yticks(ticks, [short_stop(c["stop_names"][i]) for i in ticks])
    ax.grid(axis="y", visible=False)
    ax.set_title(
        f"{METHODS[p][0]}: {len(close)} close pair{'s' if len(close) != 1 else ''} at Illini Union",
        loc="left",
        fontsize=8.5,
    )
    handles = [Line2D([], [], color=INK, lw=0.9, label="Bus")]
    if p != "none":
        handles.append(Line2D([], [], color=color(p), lw=4.5, label="Holding"))
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="none",
            mec=SHORT_DARK,
            mew=1.4,
            ms=8,
            label="Close pair, h < 0.5H",
        )
    )
    ax.legend(
        handles=handles,
        ncols=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.4),
        handlelength=1.6,
    )
    fig.tight_layout()
    return fig


def trajectory_window(
    d: dict, first: str, window: tuple[float, float] | float
) -> tuple[float, float]:
    if isinstance(window, tuple):
        return window
    c = d["report"]["calibration"]
    iu = c["iu_index"]
    target = np.diff(np.asarray(c["schedule"], dtype=float)[:, iu], prepend=np.nan)
    target[0] = target[1]
    buses = defaultdict(dict)
    for r in d["events"]:
        if r["policy"] == first and r["stop_id"] == c["stop_ids"][iu]:
            buses[int(r["bus"])] = float(r["departure_s"])
    departures = np.array([buses[m] for m in sorted(buses)])
    span = (departures[0] / 3600, departures[-1] / 3600)
    return busiest_window(close_pairs(departures, target), window, span)


def validation_route(d: dict) -> plt.Figure:
    """Observed vs. simulated no-control CV² at every stop (fitted only at the origin)."""
    report = d["report"]
    v = report["validation"]
    c = report["calibration"]
    index = {stop: i for i, stop in enumerate(c["stop_ids"])}
    rows = [r for r in v["profile"] if r["observed_cv2"] is not None]
    x = np.array([index[r["stop_id"]] for r in rows])
    obs = np.array([r["observed_cv2"] for r in rows])
    n = np.array([r["observed_n"] for r in rows])
    cv = np.sqrt(obs)
    # Delta-method 95% interval for a sample CV², normal approximation.
    obs_ci = 1.96 * 2 * cv * cv * np.sqrt((1 + 2 * cv * cv) / (2 * (n - 1)))
    sim = np.array([r["simulated_cv2"] for r in rows])
    sim_ci = np.array([r["simulated_ci95"] or 0 for r in rows])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    ax.fill_between(x, sim - sim_ci, sim + sim_ci, color=MUTED, alpha=0.2, lw=0)
    ax.plot(x, sim, color=MUTED, lw=1.7, label="Simulated, no control")
    ax.errorbar(
        x,
        obs,
        yerr=obs_ci,
        fmt="o",
        color=INK,
        ms=4,
        elinewidth=0.8,
        capsize=1.5,
        label="Observed (95% CI)",
    )
    iu = c["iu_index"]
    ax.axvline(iu, color=AXIS, lw=0.8, zorder=0)
    ax.text(
        iu + 0.15,
        1.0,
        "Illini Union",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=7,
        color=MUTED,
    )
    first, last = (short_stop(c["stop_names"][i]) for i in (x[0], x[-1]))
    ax.set_xticks([x[0], x[-1]], [first, last])
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.set_xlabel("Stops in travel order")
    ax.set_ylabel("Headway CV²")
    ax.set_ylim(0, (obs + obs_ci).max() * 1.12)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", handlelength=1.6)
    fig.tight_layout()
    return fig


def validation_distribution(d: dict) -> plt.Figure:
    """Observed vs. simulated no-control headway distribution at Illini Union."""
    c = d["report"]["calibration"]
    observed = np.array([r["observed_s"] / r["scheduled_s"] for r in c["observed"]])
    simulated = np.array(
        [
            float(r["headway_s"]) / float(r["scheduled_s"])
            for r in d["headways"]
            if r["policy"] == "none"
        ]
    )
    bins = np.arange(0, 2.51, 0.25)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    ax.axvspan(0, 0.25, color=ZONE, lw=0, zorder=0)
    ax.axvspan(1.5, 2.5, color=ZONE, lw=0, zorder=0)
    for text, xx in (("bunched", 0.125), ("large gap", 2.0)):
        ax.text(
            xx,
            1.0,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color=MUTED,
        )
    sim_share = (
        np.histogram(np.clip(simulated, 0, 2.49), bins)[0] / len(simulated) * 100
    )
    obs_share = np.histogram(np.clip(observed, 0, 2.49), bins)[0] / len(observed) * 100
    ax.bar(
        bins[:-1],
        sim_share,
        width=0.25,
        align="edge",
        color=MUTED,
        alpha=0.45,
        lw=0,
        label="Simulated, no control",
    )
    ax.stairs(
        obs_share, bins, color=INK, lw=1.5, label=f"Observed ({len(observed)} headways)"
    )
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, max(sim_share.max(), obs_share.max()) * 1.4)
    ax.set_xlabel("Headway / scheduled headway, h/H")
    ax.set_ylabel("Share of headways (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", handlelength=1.4)
    fig.tight_layout()
    return fig


ROUTE_GROUPS = {
    "schedule": ["schedule", "xuan"],
    "headway": ["headway", "daganzo"],
    "prediction": ["bartholdi", "daganzo-pilachowski", "berrebi"],
    "hybrid": ["hybrid-1", "hybrid-2"],
    "learning": ["rl"],
}
# One representative per family for the overview chart.
OVERVIEW = ["schedule", "headway", "berrebi", "rl"]


def table(d: dict) -> str:
    """IEEE-style LaTeX table of the headline metrics with 95% CIs."""
    summary, report = d["summary"], d["report"]
    observed = report["observed"]

    def pm(v, scale=1, digits=3):
        mean = v["mean"] * scale
        if v["ci95"] is None:
            return f"${mean:.{digits}f}$"
        return f"${mean:.{digits}f} \\pm {v['ci95'] * scale:.{digits}f}$"

    lines = [
        f"% Generated by `uv run sim figures` from {provenance(report)}.",
        "\\begin{table*}[t]",
        "  \\centering",
        "  \\caption{Headway regularity and holding cost at Illini Union, mean $\\pm$ 95\\% CI over paired replications}",
        "  \\label{tab:holding-summary}",
        "  \\begin{tabular}{llcccccc}",
        "    \\hline",
        "    Family & Method & CV & CV$^2$ & Bunched (\\%) & Gaps (\\%) & Hold/bus (s) & $\\Delta$ wait (s) \\\\",
        "    \\hline",
        (
            f"    -- & Observed (GTFS-RT) & ${observed['cv_h']:.3f}$ & ${observed['cv2_h']:.3f}$ & "
            f"${observed['bunched_share'] * 100:.1f}$ & ${observed['gap_share'] * 100:.1f}$ & -- & -- \\\\"
        ),
        "    \\hline",
    ]
    previous = None
    for p in d["policies"]:
        s = summary[p]
        family = METHODS[p][1]
        if previous is not None and family != previous:
            lines.append("    \\hline")
        name = (
            ""
            if family == previous
            else "Baseline"
            if family == "baseline"
            else FAMILIES[family][0]
        )
        previous = family
        method = METHODS[p][0].replace("–", "--")
        lines.append(
            f"    {name} & {method} & {pm(s['cv_h'])} & {pm(s['cv2_h'])} & "
            f"{pm(s['bunched_share'], 100, 1)} & {pm(s['gap_share'], 100, 1)} & "
            f"{pm(s['mean_hold_s_per_bus'], 1, 1)} & {pm(s['paired_delta_random_arrival_wait_s'], 1, 1)} \\\\"
        )
    lines += ["    \\hline", "  \\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def figure_set(d: dict, examples: list[str], window) -> list[tuple[str, callable]]:
    """(file name, figure factory) in reading order."""
    observed = d["report"]["observed"]
    present = set(d["policies"])
    span = trajectory_window(d, examples[0], window)
    out = [
        (
            "cv2-by-method",
            lambda: method_bars(
                d,
                "cv2_h",
                "Headway CV² at Illini Union (lower is more regular)",
                observed=observed["cv2_h"],
            ),
        ),
        ("off-target-headways", lambda: off_target(d)),
        (
            "wait-change",
            lambda: method_bars(
                d,
                "paired_delta_random_arrival_wait_s",
                "Change in mean passenger wait at Illini Union vs. no control (s)",
                digits=1,
                unit=" s",
                include_none=False,
            ),
        ),
        (
            "holding-cost",
            lambda: method_bars(
                d,
                "mean_hold_s_per_bus",
                "Holding added per bus trip (s)",
                digits=0,
                unit=" s",
                include_none=False,
            ),
        ),
        ("tradeoff-by-family", lambda: tradeoff_by_family(d)),
    ]
    overview = [p for p in OVERVIEW if p in present]
    if overview:
        out.append(
            (
                "route-cv2-overview",
                lambda: route_chart(d, overview, {p: () for p in overview}),
            )
        )
    for group, members in ROUTE_GROUPS.items():
        members = [p for p in members if p in present]
        if members:
            out.append((f"route-cv2-{group}", lambda m=members: route_chart(d, m)))
    for p in examples:
        out.append((f"trajectory-{p}", lambda p=p: trajectory(d, p, span)))
    if d["report"].get("validation"):
        out.append(("validation-route-cv2", lambda: validation_route(d)))
        out.append(
            ("validation-headway-distribution", lambda: validation_distribution(d))
        )
    return out


def build(
    run: Path,
    out: Path,
    formats: list[str],
    examples: list[str],
    window: tuple[float, float] | float,
) -> list[Path]:
    style()
    d = load(run)
    missing = [p for p in examples if p not in d["policies"]]
    if missing:
        raise ValueError(f"trajectory policies not in this run: {', '.join(missing)}")
    out.mkdir(parents=True, exist_ok=True)
    meta = provenance(d["report"])
    paths = []
    for name, make in figure_set(d, examples, window):
        paths += save(make(), out, name, formats, meta)
    tex = out / "holding-summary.tex"
    tex.write_text(table(d))
    paths.append(tex)
    return paths
