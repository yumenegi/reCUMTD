"""Figures from the collected MTD data alone, with no simulation.

    uv run python -m analysis.figures [--snapshot PATH] [--out report/figs] [--formats pdf svg]
                                      [--pair "YYYY-MM-DD HH:MM" ...] [--window HOURS]

Writes obs-bunching-by-hour, obs-bunched-pair, obs-bunched-pair-week, obs-passing-periods and
obs-headway-distribution.
"""

import argparse
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis import data, headways, silver
from sim.figures import (
    AXIS,
    DOUBLE,
    INK,
    LONG,
    MUTED,
    SHORT_DARK,
    SHORT_LIGHT,
    SINGLE,
    ZONE,
    save,
    short_stop,
    style,
)

DIRECTION = "0"
HOURS = range(8, 17)
PASSING = ((0, 5), (15, 35), (45, 60))
WEEK = [date(2026, 11, d) for d in range(16, 21)]


def weekday_13(obs: silver.Observed) -> list[headways.Headway]:
    return [h for h in obs.headways if h.stop_id == silver.ILLINI_UNION[h.direction_id] and silver.group(h) == silver.GROUPS[0]]


def provenance(obs: silver.Observed, label: str) -> str:
    days = ", ".join(str(d) for d in sorted(obs.kept))
    return f"{label}: snapshot {obs.snapshot.name}, service days {days}, GTFS-RT positions"


def by_hour(obs: silver.Observed) -> plt.Figure:
    hs = weekday_13(obs)
    rows = []
    for hour in HOURS:
        in_hour = [h for h in hs if int(h.follow.secs // 3600) == hour]
        n = len(in_hour)
        bunched = sum(h.ratio < headways.BUNCHED for h in in_hour)
        close = sum(h.ratio < headways.CLOSE for h in in_hour) - bunched
        gap = sum(h.ratio > headways.GAP for h in in_hour)
        rows.append((hour, n, bunched / n * 100, close / n * 100, gap / n * 100))
    x = np.arange(len(rows))
    bunched, close, gap = (np.array([r[i] for r in rows]) for i in (2, 3, 4))
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.4))
    ax.bar(x, bunched, 0.7, color=SHORT_DARK, lw=0, label="Bunched, h < 0.25H")
    ax.bar(x, close, 0.7, bottom=bunched, color=SHORT_LIGHT, lw=0, label="Close, 0.25H to 0.5H")
    ax.bar(x, -gap, 0.7, color=LONG, lw=0, label="Large gap, h > 1.5H")
    ax.axhline(0, color=AXIS, lw=0.8)
    top = (bunched + close).max()
    for i, r in enumerate(rows):
        ax.text(i, top * 1.18, f"n = {r[1]}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_xticks(x, [f"{h:02d}:00" for h, *_ in rows])
    ax.set_ylim(-gap.max() * 1.15, top * 1.35)
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}")
    ax.set_xlabel("Local hour a bus leaves Illini Union")
    ax.set_ylabel("Share of headways (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), handlelength=1.4)
    fig.tight_layout()
    return fig


def trips(obs: silver.Observed, day: date) -> list[list[silver.Passage]]:
    """One passage list per northbound-or-southbound trip, split where the stop order restarts."""
    order = {s: i for i, s in enumerate(obs.patterns[DIRECTION])}
    by_vehicle = defaultdict(list)
    for p in obs.passages:
        if p.day == day and p.route_id == silver.BASE_ROUTE and p.direction_id == DIRECTION:
            by_vehicle[p.vehicle_id].append(p)
    out = []
    for ps in by_vehicle.values():
        ps.sort(key=lambda p: (p.t, order[p.stop_id]))
        current = [ps[0]]
        for p in ps[1:]:
            if order[p.stop_id] <= order[current[-1].stop_id]:
                out.append(current)
                current = []
            current.append(p)
        out.append(current)
    return [t for t in out if len(t) > 1]


def pick_pair(obs: silver.Observed, when: str | None) -> headways.Headway:
    iu = silver.ILLINI_UNION[DIRECTION]
    pairs = [h for h in weekday_13(obs) if h.stop_id == iu and h.ratio < headways.BUNCHED and 8 <= h.follow.secs / 3600 < 17]
    if when:
        target = datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=data.TZ).timestamp()
        return min(pairs, key=lambda h: abs(h.follow.t - target))
    return min(pairs, key=lambda h: h.observed)


def bunched_pair(obs: silver.Observed, when: str | None, hours: float) -> tuple[plt.Figure, headways.Headway]:
    pair = pick_pair(obs, when)
    order = {s: i for i, s in enumerate(obs.patterns[DIRECTION])}
    iu = order[silver.ILLINI_UNION[DIRECTION]]
    midnight = datetime(pair.day.year, pair.day.month, pair.day.day, tzinfo=data.TZ).timestamp()
    centre = (pair.follow.t - midnight) / 3600
    lo, hi = centre - hours / 2, centre + hours / 2
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.4))
    for trip in trips(obs, pair.day):
        t = np.array([(p.t - midnight) / 3600 for p in trip])
        if t[-1] < lo or t[0] > hi:
            continue
        stops = [order[p.stop_id] for p in trip]
        mine = any(p is pair.lead or p is pair.follow for p in trip)
        ax.plot(t, stops, color=SHORT_DARK if mine else INK, lw=1.6 if mine else 0.9, zorder=3 if mine else 2)
    iu_stop = silver.ILLINI_UNION[DIRECTION]
    close = [
        (h.follow.t - midnight) / 3600
        for h in weekday_13(obs)
        if h.stop_id == iu_stop and h.day == pair.day and h.ratio < headways.CLOSE and lo <= (h.follow.t - midnight) / 3600 <= hi
    ]
    ax.plot(close, [iu] * len(close), ls="", marker="o", mfc="none", mec=SHORT_DARK, ms=9, mew=1.4, zorder=4)
    ax.axhline(iu, color=AXIS, lw=0.8, zorder=0)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(lambda x, _: f"{int(x):02d}:{round(x % 1 * 60) % 60:02d}")
    ax.set_xlabel(f"Local time, {pair.day:%A %B} {pair.day.day}")
    stops = obs.patterns[DIRECTION]
    ticks = [0, iu, len(stops) - 1]
    ax.set_yticks(ticks, [short_stop(obs.stop_names[stops[i]]) for i in ticks])
    ax.grid(axis="y", visible=False)
    ax.set_title(
        f"Observed: buses {pair.lead.vehicle_id} and {pair.follow.vehicle_id} left Illini Union "
        f"{pair.observed / 60:.1f} min apart (scheduled {pair.scheduled / 60:.0f} min)",
        loc="left",
        fontsize=8.5,
    )
    handles = [
        Line2D([], [], color=INK, lw=0.9, label="Bus trip"),
        Line2D([], [], color=SHORT_DARK, lw=1.6, label="The bunched pair"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=SHORT_DARK, mew=1.4, ms=8, label="Close pair, h < 0.5H"),
    ]
    ax.legend(handles=handles, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.3), handlelength=1.6)
    fig.tight_layout()
    return fig, pair


def pick_day_pair(obs: silver.Observed, day: date, overrides: list[str]) -> headways.Headway:
    iu = silver.ILLINI_UNION[DIRECTION]
    pairs = [h for h in weekday_13(obs) if h.stop_id == iu and h.day == day and 8 <= h.follow.secs / 3600 < 17]
    for when in overrides:
        target = datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=data.TZ)
        if target.date() == day:
            return min(pairs, key=lambda h: abs(h.follow.t - target.timestamp()))
    return min(pairs, key=lambda h: h.observed)


def bunched_pair_week(obs: silver.Observed, days: list[date], overrides: list[str], minutes: float) -> plt.Figure:
    """One time-space panel per day, each centred on that day's tightest northbound pair at Illini Union."""
    order = {s: i for i, s in enumerate(obs.patterns[DIRECTION])}
    stops = obs.patterns[DIRECTION]
    iu = order[silver.ILLINI_UNION[DIRECTION]]
    names = [short_stop(obs.stop_names[stops[i]]).replace("Square Garage South", "Sq.") for i in (0, iu, len(stops) - 1)]
    half = minutes / 2
    fig, axes = plt.subplots(len(days), 1, sharex=True, figsize=(DOUBLE, 1.2 * len(days) + 0.9), layout="constrained")
    for ax, day in zip(axes, days):
        pair = pick_day_pair(obs, day, overrides)
        for trip in trips(obs, day):
            t = np.array([(p.t - pair.follow.t) / 60 for p in trip])
            if t[-1] < -half or t[0] > half:
                continue
            mine = any(p is pair.lead or p is pair.follow for p in trip)
            ax.plot(t, [order[p.stop_id] for p in trip], color=SHORT_DARK if mine else INK, lw=1.6 if mine else 0.9, zorder=3 if mine else 2)
        close = [
            (h.follow.t - pair.follow.t) / 60
            for h in weekday_13(obs)
            if h.stop_id == silver.ILLINI_UNION[DIRECTION] and h.day == day and h.ratio < headways.CLOSE and abs(h.follow.t - pair.follow.t) / 60 <= half
        ]
        ax.plot(close, [iu] * len(close), ls="", marker="o", mfc="none", mec=SHORT_DARK, ms=8, mew=1.3, zorder=4)
        ax.axhline(iu, color=AXIS, lw=0.8, zorder=0)
        ax.set_xlim(-half, half)
        ax.set_yticks([0, iu, len(stops) - 1], names)
        ax.grid(axis="y", visible=False)
        clock = datetime.fromtimestamp(pair.follow.t, data.TZ)
        ax.set_title(
            f"{day:%a %b} {day.day}, {clock:%H:%M}: buses {pair.lead.vehicle_id} and {pair.follow.vehicle_id}, "
            f"{pair.observed / 60:.1f} min apart (scheduled {pair.scheduled / 60:.0f})",
            loc="left",
            fontsize=8,
        )
        if obs.coverage[day] < 0.9:
            ax.set_title(f"sparse pings, {obs.coverage[day]:.0%} of passages", loc="right", fontsize=7, color=MUTED)
    axes[-1].set_xlabel("Minutes from the highlighted pair's departure from Illini Union")
    axes[-1].xaxis.set_major_formatter(lambda x, _: f"{x:+.0f}" if x else "0")
    handles = [
        Line2D([], [], color=INK, lw=0.9, label="Northbound bus trip"),
        Line2D([], [], color=SHORT_DARK, lw=1.6, label="Highlighted pair"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=SHORT_DARK, mew=1.3, ms=7, label="Close pair, h < 0.5H"),
    ]
    fig.legend(handles=handles, ncols=3, loc="outside lower center", handlelength=1.6)
    return fig


def is_passing(minute: float) -> bool:
    return any(lo <= minute < hi for lo, hi in PASSING)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    prob = lambda x: math.comb(k, x) * math.comb(n1 + n2 - k, n1 - x) / math.comb(n1 + n2, n1)
    seen = prob(a)
    return sum(q for x in range(max(0, k - n2), min(k, n1) + 1) if (q := prob(x)) <= seen * (1 + 1e-9))


def passing_periods(obs: silver.Observed) -> plt.Figure:
    hs = [h for h in weekday_13(obs) if 8 <= h.follow.secs / 3600 < 17]
    minute = lambda h: h.follow.secs % 3600 / 60
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), gridspec_kw={"width_ratios": [1.7, 1]}, layout="constrained")

    edges = np.arange(0, 61, 5)
    for lo, hi in PASSING:
        left.axvspan(lo, hi, color=ZONE, lw=0, zorder=0)
    bunched, close, n = [], [], []
    for lo in edges[:-1]:
        in_bin = [h for h in hs if lo <= minute(h) < lo + 5]
        n.append(len(in_bin))
        b = sum(h.ratio < headways.BUNCHED for h in in_bin)
        bunched.append(b / len(in_bin) * 100)
        close.append((sum(h.ratio < headways.CLOSE for h in in_bin) - b) / len(in_bin) * 100)
    left.bar(edges[:-1], bunched, 5, align="edge", color=SHORT_DARK, lw=0.5, ec="white")
    left.bar(edges[:-1], close, 5, align="edge", bottom=bunched, color=SHORT_LIGHT, lw=0.5, ec="white")
    top = max(np.add(bunched, close))
    for lo, k in zip(edges[:-1], n):
        left.text(lo + 2.5, top * 1.08, f"{k}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    left.text(-1, top * 1.08, "n", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    left.set_xlim(0, 60)
    left.set_ylim(0, top * 1.25)
    left.set_xticks(edges[::3])
    left.set_xlabel("Minute of the hour a bus leaves Illini Union")
    left.set_ylabel("Share of headways (%)")
    left.set_title("Shaded: passing periods (:45 to :05 and :15 to :35)", loc="left", fontsize=8)
    left.grid(axis="x", visible=False)

    groups = (("Passing period", [h for h in hs if is_passing(minute(h))], INK), ("Other times", [h for h in hs if not is_passing(minute(h))], MUTED))
    metrics = (("Close or bunched\nh < 0.5H", headways.CLOSE), ("Bunched\nh < 0.25H", headways.BUNCHED))
    labels = []
    for row, (name, limit) in enumerate(metrics):
        counts = [sum(h.ratio < limit for h in g) for _, g, _ in groups]
        sizes = [len(g) for _, g, _ in groups]
        p = fisher(counts[0], sizes[0] - counts[0], counts[1], sizes[1] - counts[1])
        labels.append(f"{name}\np = {p:.2f}")
        for offset, (k, size, (group, _, colour)) in zip((0.16, -0.16), zip(counts, sizes, groups)):
            lo, hi = wilson(k, size)
            right.errorbar(k / size * 100, row + offset, xerr=[[k / size * 100 - lo * 100], [hi * 100 - k / size * 100]], fmt="o", color=colour, ms=4.5, lw=1.2, capsize=2, label=f"{group} (n = {size})" if row == 0 else None)
    right.set_yticks(range(len(metrics)), labels)
    right.set_ylim(-0.6, len(metrics) - 0.4)
    right.set_xlim(left=0)
    right.set_xlabel("Share of headways (%), with 95% CI")
    right.grid(axis="y", visible=False)
    right.legend(loc="center right", handlelength=1, fontsize=6.5)
    handles = [
        Line2D([], [], marker="s", ls="", color=SHORT_DARK, label="Bunched, h < 0.25H"),
        Line2D([], [], marker="s", ls="", color=SHORT_LIGHT, label="Close, 0.25H to 0.5H"),
    ]
    left.legend(handles=handles, ncols=2, loc="upper left", bbox_to_anchor=(0, -0.2), handlelength=0.8, fontsize=7)
    return fig


def distribution(obs: silver.Observed) -> plt.Figure:
    iu = set(silver.ILLINI_UNION.values())
    at_iu = [h for h in obs.headways if h.stop_id in iu]
    day13 = np.array([h.ratio for h in at_iu if silver.group(h) == silver.GROUPS[0]])
    other = np.array([h.ratio for h in at_iu if silver.group(h) != silver.GROUPS[0]])
    bins = np.arange(0, 2.51, 0.25)
    share = lambda r: np.histogram(np.clip(r, 0, 2.49), bins)[0] / len(r) * 100
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    ax.axvspan(0, 0.25, color=ZONE, lw=0, zorder=0)
    ax.axvspan(1.5, 2.5, color=ZONE, lw=0, zorder=0)
    for text, xx in (("bunched", 0.125), ("large gap", 2.0)):
        ax.text(xx, 1.0, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.bar(bins[:-1], share(other), width=0.25, align="edge", color=MUTED, alpha=0.45, lw=0, label=f"130 evening, night, weekend ({len(other)})")
    ax.stairs(share(day13), bins, color=INK, lw=1.5, label=f"13 weekday daytime ({len(day13)})")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, max(share(day13).max(), share(other).max()) * 1.7)
    ax.set_xlabel("Headway / scheduled headway, h/H")
    ax.set_ylabel("Share of headways (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", handlelength=1.4)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None, help="defaults to the newest in data/snapshots")
    ap.add_argument("--out", type=Path, default=data.ROOT / "report" / "figs")
    ap.add_argument("--formats", nargs="+", default=["pdf", "svg"])
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--pair", action="append", default=[], help="local 'YYYY-MM-DD HH:MM'; use the pair nearest it on northbound Illini Union instead of that day's tightest (repeatable)")
    ap.add_argument("--window", type=float, default=2.0, help="hours shown in the time-space figure")
    ap.add_argument("--week", nargs="+", type=date.fromisoformat, default=WEEK, help="days for the stacked figure, top to bottom (default Mon-Fri 2026-11-16 to 11-20)")
    args = ap.parse_args()

    style()
    obs = silver.collect(args.snapshot, args.min_coverage)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = save(by_hour(obs), args.out, "obs-bunching-by-hour", args.formats, provenance(obs, "13 Silver weekday, both directions"))
    fig, pair = bunched_pair(obs, args.pair[0] if args.pair else None, args.window)
    paths += save(fig, args.out, "obs-bunched-pair", args.formats, provenance(obs, f"13 Silver northbound {pair.day}"))
    everything = silver.collect(args.snapshot, 0)
    paths += save(bunched_pair_week(everything, args.week, args.pair, args.window * 60), args.out, "obs-bunched-pair-week", args.formats, provenance(everything, "13 Silver northbound, one panel per day"))
    paths += save(passing_periods(obs), args.out, "obs-passing-periods", args.formats, provenance(obs, "13 Silver weekday 08:00-17:00, both directions, Illini Union"))
    paths += save(distribution(obs), args.out, "obs-headway-distribution", args.formats, provenance(obs, "13 vs 130 Silver at Illini Union, both directions"))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
