"""Whole-route checks of the simulated no-control line against observed service.

Calibration fits dispatch and demand at the origin and from the load profile; these
statistics are measured downstream and are not fitted, so they test the model.
"""

from itertools import pairwise

import numpy as np

# GTFS-RT occupancy bands as passenger counts: midpoints of [0, seats/2],
# [seats/2, seats] and [seats, capacity]. An assumption: MTD does not publish
# the thresholds behind each category.
OCCUPANCY_BANDS = {
    "EMPTY": lambda seats, cap: 0.0,
    "MANY_SEATS_AVAILABLE": lambda seats, cap: seats / 4,
    "FEW_SEATS_AVAILABLE": lambda seats, cap: 3 * seats / 4,
    "STANDING_ROOM_ONLY": lambda seats, cap: (seats + cap) / 2,
    "FULL": lambda seats, cap: float(cap),
}


def occupancy_load(category: str | None, seats: int, capacity: int) -> float | None:
    band = OCCUPANCY_BANDS.get(category)
    return None if band is None else band(min(seats, capacity), capacity)


def within_slope(x, y, groups) -> dict:
    """Slope of y on x with a fixed effect per group, and its 95% half-width.

    Used for segment time on the leading headway: a positive slope is the
    dwell feedback that turns a long gap into a longer one.
    """
    x, y, groups = (np.asarray(v, dtype=float) for v in (x, y, groups))
    xd, yd = x.copy(), y.copy()
    for g in np.unique(groups):
        mask = groups == g
        xd[mask] -= x[mask].mean()
        yd[mask] -= y[mask].mean()
    slope = float(xd @ yd / (xd @ xd))
    residual = yd - slope * xd
    se = float(np.sqrt(residual @ residual / (len(x) - 2) / (xd @ xd)))
    return {"slope": slope, "ci95": 1.96 * se, "n": len(x)}


def lag_moments(series: list[list[float]]) -> dict:
    """Pooled variance and lag-1 autocovariance of headways within each sequence."""
    values = np.concatenate([np.asarray(s, dtype=float) for s in series])
    mean = values.mean()
    pairs = [(a - mean) * (b - mean) for s in series for a, b in pairwise(s)]
    return {
        "mean_s": float(mean),
        "var_s2": float(values.var()),
        "lag1_cov_s2": float(np.mean(pairs)),
        "n": len(values),
        "pairs": len(pairs),
    }


def ar1_dispatch(moments: dict, segment_var_s2: float, mean_offset_s: float) -> dict:
    """AR(1) origin deviations matching observed first-stop headway moments.

    With stationary deviations of sd σ and autocorrelation ρ, dispatch headways
    have variance 2σ²(1-ρ) and lag-1 covariance -σ²(1-ρ)². Independent running
    time to the first stop adds 2·var(T) and -var(T); those are removed first.
    """
    var = moments["var_s2"] - 2 * segment_var_s2
    cov = moments["lag1_cov_s2"] + segment_var_s2
    if var <= 0:
        return {"mean_s": mean_offset_s, "sd_s": 0.0, "rho": 0.0}
    rho = float(np.clip(1 + 2 * cov / var, 0, 0.95))
    sd = float(np.sqrt(var / (2 * (1 - rho))))
    return {"mean_s": mean_offset_s, "sd_s": sd, "rho": rho}


def triangular_var(low: float, mode: float, high: float) -> float:
    return (low**2 + mode**2 + high**2 - low * mode - low * high - mode * high) / 18


def simulated_feedback(results, first: int = 1, warmup: int = 2) -> dict:
    """within_slope over simulated departures, same definition as observed."""
    x, y, g = [], [], []
    for r in results:
        d = r.departures[warmup:-1]
        for n in range(first, d.shape[1] - 1):
            x.extend(d[1:, n - 1] - d[:-1, n - 1])
            y.extend(d[1:, n] - d[1:, n - 1])
            g.extend([n] * (len(d) - 1))
    return within_slope(x, y, g)


def summary(calibration: dict, route_cv: list[dict], feedback: dict) -> dict:
    """Observed vs. simulated no-control CV² at every interior stop, plus feedback."""
    observed = {r["stop_id"]: r for r in calibration["observed_profile"]}
    by_stop = {}
    for r in route_cv:
        if r["policy"] == "none":
            by_stop.setdefault(r["stop_id"], []).append(r["cv_h"] ** 2)
    rows = []
    for stop, values in by_stop.items():
        v = np.asarray(values)
        o = observed.get(stop)
        rows.append(
            {
                "stop_id": stop,
                "observed_cv2": o["cv2_h"] if o else None,
                "observed_n": o["n"] if o else 0,
                "simulated_cv2": float(v.mean()),
                "simulated_ci95": float(1.96 * v.std(ddof=1) / len(v) ** 0.5)
                if len(v) > 1
                else None,
            }
        )
    errors = [
        r["simulated_cv2"] - r["observed_cv2"]
        for r in rows
        if r["observed_cv2"] is not None
    ]
    return {
        "profile": rows,
        "cv2_rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "cv2_bias": float(np.mean(errors)) if errors else None,
        "feedback_observed": calibration["observed_feedback"],
        "feedback_simulated": feedback,
    }
