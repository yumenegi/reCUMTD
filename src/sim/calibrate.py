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
from sim import validation
from sim.model import Scenario

CACHE_VERSION = 6
# Vehicles report about every 15 s from 2026-11-12. A passage time is the midpoint
# between two pings, so its error is ~uniform over one interval; a segment time
# differences two such errors: variance 2 * 15² / 12.
PING_NOISE_VAR_S2 = 2 * 15**2 / 12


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


def load_profile(
    selected, pattern: tuple[str, ...], s: Scenario, target: float
) -> dict:
    """Stop-specific demand from mean departing load (Bellei & Gkoumas §4, eq. 26).

    The load leaving stop n is read at the next stop: a passage's occupancy is
    the last ping before the bus leaves that stop, which (with the feed's ~30 s
    occupancy lag) reflects the segment just travelled. Reading right after a
    departure would miss boardings still being counted, most of all at the PAR
    terminal, where the stop ID switches before loading ends.

    Boardings and alightings are the net load change plus a minimum turnover:
    at least `alight_probability` of arriving riders alight at each interior
    stop, more where the observed load falls. Stops with too few readings keep
    the arriving load (no net change).
    """
    readings = defaultdict(list)
    for p in selected:
        load = validation.occupancy_load(p.occupancy, s.seats, s.capacity)
        if load is not None and not p.filled:
            readings[p.stop_id].append(load)
    n_count = len(pattern)
    departing = [0.0] * n_count
    samples = [0] * n_count
    for n in range(n_count - 1):
        values = readings[pattern[n + 1]]
        samples[n] = len(values)
        if len(values) >= 10:
            departing[n] = float(np.mean(values))
        elif n:
            departing[n] = departing[n - 1]
    boarding = [0.0] * n_count
    alight = [0.0] * n_count
    alight[-1] = 1.0
    for n in range(1, n_count - 1):
        arriving = departing[n - 1]
        share = s.alight_probability
        if arriving > 0:
            share = max(share, (arriving - departing[n]) / arriving)
        alight[n] = min(1.0, share)
        boarded = departing[n] - (1 - alight[n]) * arriving
        boarding[n] = max(0.0, boarded) / (target / 60)
    return {
        "departing_load": departing,
        "samples": samples,
        "boarding_per_min": boarding,
        "alight_probability": alight,
    }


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
            s.seats,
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
    leading = {(h.follow.vehicle_id, h.follow.day, h.stop_id): h.observed for h in hs}
    segments = defaultdict(list)
    starts = defaultdict(list)
    feedback = ([], [], [])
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
                starts[n].append((a.day, a.t, dt))
                gap = leading.get((a.vehicle_id, a.day, a.stop_id))
                if gap is not None and n < len(pattern) - 1:
                    for values, v in zip(feedback, (gap, dt, n)):
                        values.append(v)
    target = float(np.median(np.diff(np.asarray(schedules)[:, 0])))
    demand = load_profile(selected, pattern, s, target)
    # Passage intervals contain running + dwell. Subtract the expected dwell of
    # the fitted demand before sampling running time so dwell isn't counted twice.
    modes, lows, highs, counts, fallbacks, scales = [], [], [], [], [], []
    for n in range(1, len(pattern)):
        arriving = demand["departing_load"][n - 1]
        expected_dwell = (
            s.door_s
            + s.board_s * demand["boarding_per_min"][n] * target / 60
            + s.alight_s * demand["alight_probability"][n] * arriving
        )
        if len(segments[n]) >= 10:
            low, mode, high = np.quantile(segments[n], [0.1, 0.5, 0.9])
        else:
            mode = float(np.median(np.diff(np.asarray(schedules), axis=1)[:, n - 1]))
            low, high = mode * 0.7, mode * 1.5
            fallbacks.append(pattern[n])
        mode, low, high = (float(x - expected_dwell) for x in (mode, low, high))
        # The 10/50/90% quantiles fix the shape. The spread is then scaled so the
        # triangular variance equals the running-time variance that differs
        # between consecutive buses (half the variance of their difference, which
        # drops conditions shared by both), less ping-timing noise. Using the
        # quantiles as hard bounds understated running-time variability.
        scale = 1.0
        rows = sorted(starts[n])
        diffs = [
            b[2] - a[2]
            for a, b in pairwise(rows)
            if a[0] == b[0] and b[1] - a[1] < 1.5 * target
        ]
        spread = validation.triangular_var(low, mode, high)
        if len(diffs) >= 10 and spread > 0:
            wanted = max(np.var(diffs) / 2 - PING_NOISE_VAR_S2, 0.0)
            scale = float(np.sqrt(wanted / spread))
        low, high = mode - scale * (mode - low), mode + scale * (high - mode)
        if len(segments[n]) >= 10:
            # Widening a skewed triangle moves its mean; keep the observed mean.
            shift = (
                float(np.mean(segments[n])) - expected_dwell - (low + mode + high) / 3
            )
            low, mode, high = low + shift, mode + shift, high + shift
        modes.append(max(1.0, mode))
        lows.append(max(1.0, min(low, modes[-1])))
        highs.append(max(modes[-1] + 1, high))
        scales.append(scale)
        counts.append(len(segments[n]))
    offsets = []
    for p in selected:
        if p.stop_id != pattern[0] or p.filled:
            continue
        sched = schedule_for(p.day, p.stop_id)
        if sched:
            nearest = min(sched, key=lambda t: abs(t - p.secs))
            if abs(p.secs - nearest) <= target / 2:
                offsets.append(p.secs - nearest)
    # Headway moments at the first stop past the terminal fix the AR(1) spread and
    # persistence; the nearest-schedule offsets (truncated at ±H/2) give only the mean.
    sequences = defaultdict(list)
    for h in sorted(hs, key=lambda h: h.follow.t):
        if h.stop_id == pattern[1]:
            sequences[h.day].append(h.observed)
    moments = validation.lag_moments(list(sequences.values()))
    segment_var = validation.triangular_var(lows[0], modes[0], highs[0])
    dispatch = validation.ar1_dispatch(
        moments, segment_var, float(np.median(offsets)) if offsets else 0.0
    )
    dispatch["fit"] = {
        "stop_id": pattern[1],
        **moments,
        "segment_var_s2": segment_var,
        "nearest_schedule_offsets": len(offsets),
    }
    profile = []
    for n, stop in enumerate(pattern[1:-1], 1):
        h = np.asarray([x.observed for x in hs if x.stop_id == stop])
        if len(h) >= 10:
            cv = float(h.std() / h.mean())
            profile.append(
                {
                    "stop_index": n,
                    "stop_id": stop,
                    "n": len(h),
                    "cv_h": cv,
                    "cv2_h": cv * cv,
                }
            )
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
        "segment_spread_scale": scales,
        "schedule_fallback_stops": fallbacks,
        "dispatch": dispatch,
        "boarding_per_min": demand["boarding_per_min"],
        "alight_probability": demand["alight_probability"],
        "load_profile": demand,
        "initial_load": demand["departing_load"][0],
        "observed_profile": profile,
        "observed_feedback": validation.within_slope(*feedback),
        "schedule": schedules,
        "assumptions": [
            "Demand follows Bellei & Gkoumas §4: stop-specific boardings and alighting shares fitted to the mean load profile from GTFS-RT occupancy categories, mapped to band midpoints for the assumed seats/capacity. Turnover beyond the net load change is the assumed minimum alighting share. Not APC counts.",
            "Origin dispatch deviations are stationary AR(1), fitted to observed headway variance and lag-1 covariance at the first stop past the terminal.",
            "Dwell coefficients and capacity are scenario assumptions.",
            "Running time is triangular: shape from 10/50/90% inferred departure intervals minus expected dwell, spread scaled to the consecutive-bus running-time variance less ping-timing noise, shifted to the observed mean.",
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
