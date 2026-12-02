"""Build a reproducible Silver scenario and a separate observed headway baseline."""

import bisect
import hashlib
import json
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, time
from itertools import pairwise
from pathlib import Path

import numpy as np

from analysis import data, gtfs, headways, passages
from sim.model import Scenario

CACHE_VERSION = 4


def polling_gaps(polls: list[tuple[int, str | None]]) -> list[tuple[int, int]]:
    """Include the whole interval from last success to recovery after an error."""
    gaps = []
    previous = None
    failed = False
    for timestamp, error in polls:
        if error is not None:
            failed = True
        else:
            if previous is not None and (failed or timestamp - previous > 90):
                gaps.append((previous, timestamp))
            previous, failed = timestamp, False
    if failed and previous is not None:
        gaps.append((previous, polls[-1][0]))
    return gaps


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibration(
    direction: str,
    s: Scenario,
    start_hour: int = 8,
    end_hour: int = 17,
    min_coverage: float = 0.9,
    refresh: bool = False,
) -> dict:
    snapshot = data.newest_snapshot()
    signature = {
        "version": CACHE_VERSION,
        "snapshot": snapshot.name,
        "size": snapshot.stat().st_size,
        "mtime_ns": snapshot.stat().st_mtime_ns,
        "direction": direction,
        "start_hour": start_hour,
        "end_hour": end_hour,
        "min_coverage": min_coverage,
        "dwell_assumptions": [
            s.demand_per_min,
            s.alight_probability,
            s.door_s,
            s.board_s,
            s.alight_s,
            s.capacity,
        ],
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    cache = data.ROOT / "output" / "cache" / f"calibration-{key}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    with closing(data.connect(snapshot)) as conn:
        versions = data.gtfs_versions(conn)
        if not versions:
            raise ValueError("snapshot has no GTFS versions")
        latest = gtfs.load(versions[-1][1], ("13", "130"))
        patterns = {d: latest.main_pattern("SILVER", d) for d in ("0", "1")}
        pattern = patterns[direction]
        iu = "IU:1" if direction == "0" else "IU:9"
        raw = list(passages.detect(conn, ["SILVER"], patterns))
        t_min, t_max = conn.execute("select min(ts), max(ts) from positions").fetchone()
        polls = conn.execute(
            "select fetched_at,error from feed_polls where feed='vehicle-positions' order by fetched_at"
        ).fetchall()
        gtfs_rows = conn.execute("select path,sha256 from gtfs_versions").fetchall()
    gaps = polling_gaps(polls)
    gap_starts = [a for a, _ in gaps]

    def in_gap(a, b):
        i = bisect.bisect_right(gap_starts, b) - 1
        return i >= 0 and gaps[i][1] >= a

    def schedule_for(day, stop):
        g = gtfs.load(data.gtfs_for_day(versions, day), ("13",))
        return g.scheduled_departures(day, stop)

    day_stats = []
    kept = set()
    for day in sorted({p.day for p in raw}):
        midnight = datetime.combine(day, time(), data.TZ).timestamp()
        expected = [
            t for t in schedule_for(day, iu) if start_hour * 3600 <= t < end_hour * 3600
        ]
        observed = [
            p
            for p in raw
            if p.day == day
            and p.stop_id == iu
            and start_hour * 3600 <= p.secs < end_hour * 3600
        ]
        coverage = len(observed) / len(expected) if expected else 0
        reason = "kept"
        if day.weekday() >= 5:
            reason = "weekend"
        elif date(2026, 11, 21) <= day <= date(2026, 11, 29):
            reason = "Thanksgiving break"
        elif midnight + start_hour * 3600 < t_min or midnight + end_hour * 3600 > t_max:
            reason = "incomplete collection window"
        elif day < date(2026, 11, 12):
            reason = "sparse early pings"
        elif coverage < min_coverage:
            reason = "low passage coverage"
        elif not expected:
            reason = "no scheduled service"
        if reason == "kept":
            kept.add(day)
        day_stats.append(
            {
                "day": str(day),
                "observed": len(observed),
                "scheduled": len(expected),
                "coverage": coverage,
                "reason": reason,
            }
        )
    if not kept:
        raise ValueError(
            "no complete regular weekday has enough coverage; widen the window or lower --min-coverage"
        )
    selected = [
        p
        for p in raw
        if p.day in kept
        and p.direction_id == direction
        and start_hour * 3600 <= p.secs < end_hour * 3600
    ]
    hs = headways.pair(selected, schedule_for, {pattern[0], pattern[-1]})
    before = len(hs)
    hs = [h for h in hs if not in_gap(h.lead.t, h.follow.t)]
    observed_hs = [h for h in hs if h.stop_id == iu]
    if len(observed_hs) < 5:
        raise ValueError("too few observed Illini Union headways for calibration")
    # A homogeneous weekday 13 pattern, never mix shortened/extended 130 trips.
    representative = max(kept)
    g = gtfs.load(data.gtfs_for_day(versions, representative), ("13",))
    active = g.active_services(representative)
    schedules = []
    for trip_id, trip in g.trips.items():
        rows = g.stop_times.get(trip_id, [])
        if (
            trip["service_id"] in active
            and trip["direction_id"] == direction
            and tuple(stop for _, stop, _ in rows) == pattern
        ):
            times = [dep for _, _, dep in rows]
            if start_hour * 3600 <= times[pattern.index(iu)] < end_hour * 3600:
                schedules.append(times)
    schedules.sort()
    if len(schedules) < 7:
        raise ValueError("not enough full-pattern scheduled trips in the chosen window")
    by_bus_day = defaultdict(list)
    for p in selected:
        by_bus_day[(p.vehicle_id, p.day)].append(p)
    index = {stop: i for i, stop in enumerate(pattern)}
    segments = defaultdict(list)
    for ps in by_bus_day.values():
        ps.sort(key=lambda p: p.t)
        for a, b in pairwise(ps):
            n = index[b.stop_id]
            dt = b.t - a.t
            if (
                index[a.stop_id] + 1 == n
                and not a.filled
                and not b.filled
                and 5 < dt < 600
                and not in_gap(a.t, b.t)
            ):
                segments[n].append(dt)
    # Passage intervals contain running + dwell. Subtract scenario-assumed
    # expected dwell before sampling running time so dwell isn't counted twice.
    target = float(np.median(np.diff(np.asarray(schedules)[:, 0])))
    modes, lows, highs, counts, fallbacks = [], [], [], [], []
    for n in range(1, len(pattern)):
        rate = s.demand_per_min / 60 * (2.5 if pattern[n] == iu else 1)
        expected_board = rate * target
        expected_dwell = s.door_s + (s.board_s + s.alight_s) * expected_board
        if len(segments[n]) >= 10:
            low, mode, high = np.quantile(segments[n], [0.1, 0.5, 0.9])
        else:
            mode = float(np.median(np.diff(np.asarray(schedules), axis=1)[:, n - 1]))
            low, high = mode * 0.7, mode * 1.5
            fallbacks.append(pattern[n])
        modes.append(max(1, float(mode - expected_dwell)))
        lows.append(max(1, float(low - expected_dwell)))
        highs.append(max(modes[-1] + 1, float(high - expected_dwell)))
        counts.append(len(segments[n]))
    dispatch_offsets = []
    for p in selected:
        if p.stop_id != pattern[0] or p.filled:
            continue
        sched = schedule_for(p.day, p.stop_id)
        if sched:
            nearest = min(sched, key=lambda t: abs(t - p.secs))
            if abs(p.secs - nearest) <= target / 2:
                dispatch_offsets.append(p.secs - nearest)
    if not dispatch_offsets:
        dispatch_offsets = [0]
    rows = [
        {
            "day": str(h.day),
            "stop_id": h.stop_id,
            "observed_s": h.observed,
            "scheduled_s": h.scheduled,
            "ratio": h.ratio,
            "lead_vehicle": h.lead.vehicle_id,
            "follow_vehicle": h.follow.vehicle_id,
            "filled": h.follow.filled or h.lead.filled,
        }
        for h in observed_hs
    ]
    metadata = (
        data.DATA
        / ".cache"
        / "huggingface"
        / "download"
        / "snapshots"
        / (snapshot.name + ".metadata")
    )
    commit = metadata.read_text().splitlines()[0] if metadata.exists() else None
    result = {
        "signature": signature,
        "snapshot": snapshot.name,
        "dataset_commit": commit,
        "snapshot_sha256": sha256(snapshot),
        "snapshot_latest_local": datetime.fromtimestamp(t_max, data.TZ).isoformat(),
        "direction": direction,
        "stop_ids": list(pattern),
        "stop_names": [g.stop_names[stop] for stop in pattern],
        "iu_index": pattern.index(iu),
        "representative_service_day": str(representative),
        "gtfs": [{"path": p, "sha256": digest} for p, digest in gtfs_rows],
        "days": day_stats,
        "kept_days": sorted(map(str, kept)),
        "observed": rows,
        "poll_gap_excluded_headways": before - len(hs),
        "segment_mode_s": modes,
        "segment_low_s": lows,
        "segment_high_s": highs,
        "segment_samples": counts,
        "schedule_fallback_stops": fallbacks,
        "dispatch_offsets_s": dispatch_offsets,
        "initial_load": 0,
        "schedule": schedules,
        "assumptions": [
            "Passenger arrival rates, capacity, initial load and dwell coefficients are scenario assumptions, not APC measurements.",
            "Running time is a triangular approximation fitted to 10/50/90% inferred departure intervals minus assumed mean dwell.",
            "Position stop changes give approximate departures; skipped stops are imputed, not directly observed.",
            "No overtaking, closed doors during holds, independent one-way trips; no fleet circulation or shared-route interaction.",
            "Predictions use causal last-known departures and scheduled remaining time, not future simulated travel draws.",
            "Berrebi uses point predictions (degenerate distributions), without the paper's particle filter.",
            "Random-arrival wait is E[h²]/(2E[h]); it excludes capacity denial and is not measured passenger waiting time.",
            "Learning-based options are tabular holding and optional Double DQN prototypes, not a reproduction of Rodriguez's cooperative holding-and-skipping method.",
        ],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=2))
    return result
