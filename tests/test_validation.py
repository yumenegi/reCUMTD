from datetime import date

import numpy as np
import pytest

from analysis.passages import Passage
from sim.calibrate import load_profile
from sim.model import Scenario, dispatch_offsets
from sim.validation import (
    ar1_dispatch,
    lag_moments,
    occupancy_load,
    within_slope,
)


def test_ar1_dispatch_recovers_spread_and_persistence():
    rng = np.random.default_rng(1)
    offsets = dispatch_offsets({"mean_s": 0, "sd_s": 150, "rho": 0.6}, rng, 200_001)
    travel = rng.normal(0, 30, offsets.size)
    headways = np.diff(offsets + travel) + 600
    fit = ar1_dispatch(lag_moments([headways.tolist()]), 30**2, 12.0)
    assert fit["rho"] == pytest.approx(0.6, abs=0.02)
    assert fit["sd_s"] == pytest.approx(150, rel=0.03)
    assert fit["mean_s"] == 12.0


def test_within_slope_removes_group_means():
    x = np.tile(np.arange(10.0), 3)
    groups = np.repeat([1, 2, 3], 10)
    y = 0.05 * x + 100 * groups
    fit = within_slope(x, y, groups)
    assert fit["slope"] == pytest.approx(0.05)
    assert fit["n"] == 30


def test_occupancy_bands_are_ordered_and_capped():
    loads = [
        occupancy_load(c, 38, 60)
        for c in (
            "EMPTY",
            "MANY_SEATS_AVAILABLE",
            "FEW_SEATS_AVAILABLE",
            "STANDING_ROOM_ONLY",
            "FULL",
        )
    ]
    assert loads == sorted(loads) and loads[0] == 0 and loads[-1] == 60
    assert occupancy_load(None, 38, 60) is None


def test_load_profile_conserves_observed_loads():
    pattern = ("T0", "A", "B", "C", "T1")
    occupancy = {
        "A": "MANY_SEATS_AVAILABLE",
        "B": "FEW_SEATS_AVAILABLE",
        "C": "FEW_SEATS_AVAILABLE",
        "T1": "EMPTY",
    }
    selected = [
        Passage("v", "R", stop, "0", 0.0, date(2026, 11, 12), 0.0, occ, False)
        for stop, occ in occupancy.items()
        for _ in range(12)
    ]
    s = Scenario(seats=40, alight_probability=0.1)
    demand = load_profile(selected, pattern, s, 600)
    departing = demand["departing_load"]
    assert departing[:4] == [10, 30, 30, 0]
    for n in range(1, 4):
        arriving = departing[n - 1]
        board = demand["boarding_per_min"][n] * 10
        alight = demand["alight_probability"][n]
        assert alight >= 0.1
        assert arriving * (1 - alight) + board == pytest.approx(departing[n])
    assert demand["alight_probability"][-1] == 1
