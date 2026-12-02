"""Fast recursive one-way line model after Bellei & Gkoumas (2010), §3.

The recurrence disallows overtaking: TA[m,n] >= TD[m-1,n] + clearance.
Stops are processed upstream to downstream, buses in dispatch order.
"""

from dataclasses import asdict, dataclass
from math import exp, lgamma, log, log1p
from typing import Protocol

import numpy as np

from sim.policies import Context, hold


@dataclass(frozen=True)
class Scenario:
    capacity: int = 60
    seats: int = 38
    alight_probability: float = 0.05
    door_s: float = 5
    board_s: float = 2
    alight_s: float = 1
    clearance_s: float = 2
    max_hold_s: float = 120
    alpha: float = 0.5
    beta: float = 0.05
    demand_scale: float = 1
    travel_scale: float = 1

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("scenario inputs must be finite and nonnegative")
        if self.capacity < 1 or not isinstance(self.capacity, int):
            raise ValueError("capacity must be a positive integer")
        if self.seats < 1 or not isinstance(self.seats, int):
            raise ValueError("seats must be a positive integer")
        if self.alight_probability > 1 or self.alpha > 1:
            raise ValueError("alight probability and alpha must be in [0,1]")
        if self.travel_scale <= 0:
            raise ValueError("travel scale must be positive")


@dataclass
class Result:
    policy: str
    seed: int
    arrivals: np.ndarray
    departures: np.ndarray
    holds: np.ndarray
    loads: np.ndarray
    boards: np.ndarray
    alights: np.ndarray
    queues: np.ndarray
    target: np.ndarray
    iu_index: int

    def metrics(self, warmup: int = 2) -> dict:
        # Exclude both ends for every method, including the scheduled baseline.
        end = len(self.departures) - 1
        h, targets = self.iu_headways(warmup)
        if len(h) < 2:
            raise ValueError("at least seven departures are required for evaluation")
        mean = float(h.mean())
        wait = float(np.mean(h * h) / (2 * mean))
        sched_wait = float(np.mean(targets * targets) / (2 * targets.mean()))
        return {
            "policy": self.policy,
            "seed": self.seed,
            "n_headways": len(h),
            "mean_headway_s": mean,
            "cv_h": float(h.std() / mean),
            "cv2_h": float((h.std() / mean) ** 2),
            "cv_residual": float((h - targets).std() / targets.mean()),
            "bunched_share": float(np.mean(h < 0.25 * targets)),
            "close_share": float(np.mean(h < 0.5 * targets)),
            "gap_share": float(np.mean(h > 1.5 * targets)),
            "random_arrival_wait_s": wait,
            "excess_wait_s": wait - sched_wait,
            "mean_hold_s_per_bus": float(self.holds[warmup:end].sum(axis=1).mean()),
            "onboard_hold_passenger_s": float(
                (self.holds[warmup:end] * self.loads[warmup:end]).sum()
            ),
            "boardings": float(self.boards[warmup:end].sum()),
            "end_queue_passengers": float(self.queues[-1].sum()),
            "peak_load": int(self.loads.max()),
            "route_mean_cv_h": float(np.mean(self.stop_cvs(warmup))),
        }

    def stop_cvs(self, warmup: int = 2) -> list[float]:
        """Headway CV at every interior stop, with the same boundary trimming."""
        end = len(self.departures) - 1
        cvs = []
        for n in range(1, self.departures.shape[1] - 1):
            h = np.diff(self.departures[warmup:end, n])
            cvs.append(float(h.std() / h.mean()))
        return cvs

    def iu_headways(self, warmup: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Illini Union headways and their scheduled targets, as used by metrics()."""
        end = len(self.departures) - 1
        h = np.diff(self.departures[warmup:end, self.iu_index])
        return h, self.target[warmup + 1 : end, self.iu_index]


class Learner(Protocol):
    def choose(self, c: Context) -> float: ...
    def feedback(self, c: Context, seconds: float) -> None: ...


def dwell(queue: float, alight: int, residual: int, rate: float, s: Scenario):
    """Equations 16–21: expected arrivals during dwell, fractional passenger mass.

    Q at arrival is stochastic. Within-dwell arrivals use the paper's fluid
    approximation, including passengers left behind when the bus fills.
    """
    initial = min(queue, residual)
    base = s.door_s + s.board_s * initial + s.alight_s * alight
    potential_extra = rate * base / (1 - s.board_s * rate)
    extra_board = min(max(0, residual - initial), potential_extra)
    duration = base + s.board_s * extra_board
    boarded = initial + extra_board
    remaining = max(0, queue + rate * duration - boarded)
    return duration, boarded, remaining


def simulate(
    calibration: dict,
    s: Scenario,
    policy: str,
    seed: int,
    controls: tuple[int, ...],
    learner: Learner | None = None,
) -> Result:
    schedule = np.asarray(calibration["schedule"], dtype=float)
    m_count, n_count = schedule.shape
    if m_count < 7:
        raise ValueError("at least seven scheduled trips are needed")
    if any(i <= 0 or i >= n_count - 1 for i in controls):
        raise ValueError("control points must be interior stops")
    if policy == "rl" and learner is None:
        raise ValueError("RL needs a trained model; use sim train first")
    target = np.empty_like(schedule)
    target[1:] = np.diff(schedule, axis=0)
    target[0] = target[1]
    if np.any(target <= 0):
        raise ValueError("schedule must have strictly ordered departures at every stop")
    # Independent indexed streams keep exogenous draws paired across policies,
    # even when their queues, loads and number of holds differ.
    travel_rng, passenger_rng, alight_rng, dispatch_rng = [
        np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(4)
    ]
    uniforms_p = passenger_rng.random((m_count, n_count))
    uniforms_a = alight_rng.random((m_count, n_count))
    modes = np.asarray(calibration["segment_mode_s"]) * s.travel_scale
    lows = np.minimum(np.asarray(calibration["segment_low_s"]) * s.travel_scale, modes)
    highs = np.maximum(
        np.asarray(calibration["segment_high_s"]) * s.travel_scale, modes + 0.01
    )
    travel = travel_rng.triangular(lows, modes, highs, (m_count, n_count - 1))
    dispatch = schedule[:, 0] + dispatch_offsets(
        calibration["dispatch"], dispatch_rng, m_count
    )
    dispatch = np.maximum.accumulate(dispatch + np.arange(m_count) * 1e-6)
    arrival, dep, holds, loads, boards, alights, queues = [
        np.zeros_like(schedule) for _ in range(7)
    ]
    iu = calibration["iu_index"]
    # Stop-specific demand after Bellei & Gkoumas §4, fitted to the observed load profile.
    rates = (
        np.asarray(calibration["boarding_per_min"], dtype=float) * s.demand_scale / 60
    )
    alight_p = np.asarray(calibration["alight_probability"], dtype=float)
    if s.board_s * rates.max() >= 1:
        raise ValueError("dwell arrivals require board_s * peak arrival rate < 1")
    initial_load = min(s.capacity, calibration.get("initial_load", 0))
    # Terminal dispatch is exogenous, as in the paper's boundary condition.
    arrival[:, 0] = dep[:, 0] = dispatch
    loads[:, 0] = initial_load
    for n in range(1, n_count):
        last_dep = None
        queue = 0.0
        rate = rates[n] if n < n_count - 1 else 0
        for m in range(m_count):
            now = dep[m, n - 1] + travel[m, n - 1]
            if last_dep is not None:
                now = max(now, last_dep + s.clearance_s)
            arrival[m, n] = now
            gap = target[m, n] if last_dep is None else now - last_dep
            # Inverse CDF via a per-cell uniform preserves common random numbers.
            queue += poisson_quantile(uniforms_p[m, n], rate * gap)
            incoming = loads[m, n - 1]
            alight = (
                incoming
                if n == n_count - 1
                else binomial_quantile(uniforms_a[m, n], int(incoming), alight_p[n])
            )
            duration, boarded, queue = dwell(
                queue, alight, s.capacity - incoming + alight, rate, s
            )
            ready = now + duration
            load = incoming - alight + boarded
            alights[m, n], boards[m, n] = alight, boarded
            loads[m, n] = load
            if n in controls:
                # Only state at or before ready is visible: last reached stop and
                # mean remaining scheduled intervals. Never read future travel draws.
                predictions = []
                for follower in range(m + 1, m_count):
                    known = np.flatnonzero(dep[follower, :n] <= ready)
                    known = known[dep[follower, known] > 0]
                    if len(known):
                        k = int(known[-1])
                        estimate = (
                            dep[follower, k]
                            + schedule[follower, n]
                            - schedule[follower, k]
                        )
                    else:
                        estimate = schedule[follower, n]
                    predictions.append(max(ready, float(estimate)))
                predictions = tuple(sorted(predictions))
                context = Context(
                    ready,
                    last_dep,
                    schedule[m, n],
                    target[m, n],
                    predictions,
                    n == iu,
                    round(load),
                    s.capacity,
                    m,
                    n,
                )
                seconds = (
                    learner.choose(context)
                    if policy == "rl"
                    else hold(policy, context, s.alpha, s.beta, s.max_hold_s)
                )
                seconds = min(s.max_hold_s, max(0, seconds))
                holds[m, n] = seconds
                if policy == "rl":
                    learner.feedback(context, seconds)
                # Closed doors during holding: arrivals queue for the next bus.
                queue += rate * seconds
                ready += seconds
            dep[m, n] = ready
            queues[m, n] = queue
            last_dep = ready
    return Result(
        policy, seed, arrival, dep, holds, loads, boards, alights, queues, target, iu
    )


def _quantile_from_mode(u, mode, mass, down, up, maximum=None):
    """Stable inverse CDF when the probability at zero underflows."""
    if u <= 0:
        return 0
    lower = [(mode, mass)]
    k, p = mode, mass
    while k > 0 and p > 0:
        p *= down(k)
        k -= 1
        lower.append((k, p))
    cumulative = 0.0
    for k, p in reversed(lower):
        cumulative += p
        if u <= cumulative:
            return k
    k, p = mode, mass
    while p > 0 and (maximum is None or k < maximum):
        p *= up(k)
        k += 1
        cumulative += p
        if u <= cumulative:
            return k
    return k


def dispatch_offsets(d: dict, rng: np.random.Generator, count: int) -> np.ndarray:
    """Stationary AR(1) deviations from the timetable at the origin terminal.

    Consecutive departures share lateness (rho), so a late bus tends to be
    followed by late buses, as observed, instead of independent draws that
    force alternating short/long headways.
    """
    rho, sd = d["rho"], d["sd_s"]
    eps = rng.standard_normal(count)
    out = np.empty(count)
    out[0] = eps[0] * sd
    for m in range(1, count):
        out[m] = rho * out[m - 1] + np.sqrt(1 - rho * rho) * sd * eps[m]
    return d["mean_s"] + out


def poisson_quantile(u: float, mean: float) -> int:
    if mean <= 0:
        return 0
    if mean > 500:
        mode = int(mean)
        mass = exp(-mean + mode * log(mean) - lgamma(mode + 1))
        return _quantile_from_mode(
            u, mode, mass, lambda k: k / mean, lambda k: mean / (k + 1)
        )
    probability = float(np.exp(-mean))
    cumulative = probability
    k = 0
    while u > cumulative and k < 10000:
        k += 1
        probability *= mean / k
        cumulative += probability
    return k


def binomial_quantile(u: float, count: int, probability: float) -> int:
    if count == 0 or probability == 0:
        return 0
    if probability == 1:
        return count
    mass = (1 - probability) ** count
    if mass == 0:
        mode = int((count + 1) * probability)
        mass = exp(
            lgamma(count + 1)
            - lgamma(mode + 1)
            - lgamma(count - mode + 1)
            + mode * log(probability)
            + (count - mode) * log1p(-probability)
        )
        return _quantile_from_mode(
            u,
            mode,
            mass,
            lambda k: k * (1 - probability) / ((count - k + 1) * probability),
            lambda k: (count - k) * probability / ((k + 1) * (1 - probability)),
            count,
        )
    cumulative = mass
    k = 0
    while u > cumulative and k < count:
        k += 1
        mass *= (count - k + 1) / k * probability / (1 - probability)
        cumulative += mass
    return k
