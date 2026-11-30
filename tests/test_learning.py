import numpy as np
import pytest

from sim import learning
from sim.model import Scenario


def test_training_is_reproducible_and_updates_table(line, tmp_path):
    s = Scenario()
    a = learning.train(line, s, (2,), tmp_path / "a.json", 8, 12)
    b = learning.train(line, s, (2,), tmp_path / "b.json", 8, 12)
    np.testing.assert_array_equal(a["q"], b["q"])
    assert np.any(np.asarray(a["q"]) != 0)
    learning.load(tmp_path / "a.json", line, s, (2,), [12, 13])
    with pytest.raises(ValueError, match="overlap"):
        learning.load(tmp_path / "a.json", line, s, (2,), a["training_seeds"][:1])
    with pytest.raises(ValueError, match="different calibration"):
        learning.load(tmp_path / "a.json", line, Scenario(max_hold_s=30), (2,), [1])
