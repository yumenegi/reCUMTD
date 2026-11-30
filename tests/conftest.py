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
        "dispatch_offsets_s": [-200, 0, 40, 80],
        "initial_load": 10,
    }
