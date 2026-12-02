"""Berrebi et al., Table 2 (2018), plus the two Section 5.2 hybrids.

Times are seconds. Negative holds are clipped; caps are operational scenario inputs.
Predictions are causal expected arrival times, not future simulated realizations.
"""

from dataclasses import dataclass

import numpy as np

POLICIES = {
    "none": "No holding",
    "schedule": "Wait for timetable",
    "headway": "Keep the planned gap",
    "daganzo": "Partly restore the gap",
    "xuan": "Balance timetable and gap",
    "bartholdi": "Use the next bus's ETA",
    "daganzo-pilachowski": "Balance front and rear gaps",
    "berrebi": "Spread the largest fleet gap",
    "hybrid-1": "Next-bus ETA + gap balancing",
    "hybrid-2": "Fleet spacing + gap balancing",
    "rl": "Learned holding (tabular Q)",
}

POLICY_DESCRIPTIONS = {
    "none": "Leave as soon as boarding is finished.",
    "schedule": "Hold an early bus until its scheduled departure.",
    "headway": "Hold until the time since the previous bus reaches the scheduled gap.",
    "daganzo": "Correct part of a short gap instead of waiting for the full scheduled gap.",
    "xuan": "Combine how early the bus is with how close it is to the bus ahead.",
    "bartholdi": "Hold for a share of the following bus's predicted arrival time, with a minimum front gap.",
    "daganzo-pilachowski": "Use both the gap ahead and the predicted gap behind to choose a hold.",
    "berrebi": "Look at all following buses and distribute the largest predicted relative gap.",
    "hybrid-1": "Use the next bus's ETA at Illini Union and balance front/rear gaps at other controls.",
    "hybrid-2": "Use fleet-wide predictions at Illini Union and balance front/rear gaps at other controls.",
    "rl": "A trained table chooses a hold from the front gap, predicted rear gap and onboard load.",
}


@dataclass(frozen=True)
class Context:
    now: float
    last_departure: float | None
    scheduled: float
    target: float
    predictions: tuple[float, ...] = ()
    main_control: bool = False
    load: int = 0
    capacity: int = 60
    vehicle_index: int = 0
    stop_index: int = 0

    @property
    def forward(self):
        return (
            self.target
            if self.last_departure is None
            else self.now - self.last_departure
        )


def hold(policy: str, c: Context, alpha: float, beta: float, cap: float) -> float:
    if policy not in POLICIES or policy == "rl":
        raise ValueError(f"unknown formula policy: {policy}")
    if policy == "hybrid-1":
        policy = "bartholdi" if c.main_control else "daganzo-pilachowski"
    elif policy == "hybrid-2":
        policy = "berrebi" if c.main_control else "daganzo-pilachowski"
    deficit = c.target - c.forward
    if policy == "none":
        raw = 0
    elif policy == "schedule":
        raw = c.scheduled - c.now
    elif c.last_departure is None:
        raw = 0  # no invented predecessor at the start of the horizon
    elif policy == "headway":
        raw = deficit
    elif policy == "daganzo":
        raw = (alpha + beta) * deficit
    elif policy == "xuan":
        raw = beta * deficit + alpha * (c.scheduled - c.now)
    elif policy in {"bartholdi", "daganzo-pilachowski", "berrebi"}:
        if not c.predictions:
            return 0  # finite-horizon boundary: no invented following bus
        backward = max(0, c.predictions[0] - c.now)
        if policy == "bartholdi":
            raw = max(c.target / 2 - c.forward, alpha * backward)
        elif policy == "daganzo-pilachowski":
            raw = (alpha + beta) * deficit - alpha * (c.target - backward)
        else:
            # Table 2 eq. 7 with a point-mass arrival distribution. No claim of
            # reproducing the particle-filter uncertainty model in that paper.
            relative = [(t - c.now) / r for r, t in enumerate(c.predictions, 1)]
            r = int(np.argmax(relative)) + 1
            raw = (relative[r - 1] - c.forward) / (1 + 1 / r)
    else:
        raise ValueError(f"unknown policy: {policy}")
    return min(cap, max(0.0, float(raw)))
