import numpy as np
import pytest


@pytest.fixture
def line():
    schedule = np.arange(16)[:, None] * 600 + np.arange(6)[None, :] * 100 + 8 * 3600
    return {
        "signature": {"fixture": 1},
        "snapshot": "test.sqlite",
        "schedule": schedule.tolist(),
        "iu_index": 2,
        "stop_ids": ["A", "B", "IU:1", "D", "E", "F"],
        "segment_mode_s": [80] * 5,
        "segment_low_s": [50] * 5,
        "segment_high_s": [180] * 5,
        "dispatch": {"mean_s": 30, "sd_s": 90, "rho": 0.5},
        "boarding_per_min": [0, 0.6, 1.5, 0.6, 0.3, 0],
        "alight_probability": [0, 0.1, 0.4, 0.2, 0.3, 1],
        "initial_load": 10,
    }
