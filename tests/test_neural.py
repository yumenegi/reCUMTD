import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="optional neural extra is not installed")

from sim import learning
from sim.model import Scenario, simulate
from sim.neural import CONFIG, NeuralPolicy
from sim.policies import Context


def test_network_is_small_and_observations_include_stop_and_time():
    agent = NeuralPolicy(120, 17)
    assert sum(p.numel() for p in agent.net.parameters()) == 5126
    c = Context(30000, 29400, 30000, 600, (30600,), load=30, stop_index=9)
    state = agent.features(c)
    assert state.shape == (8,)
    assert np.isfinite(state).all()
    assert state[2] == 0.5
    assert state[3] == 9 / 16
    for context in (
        Context(30000, None, 30000, 600, (30600,)),
        Context(30000, 29400, 30000, 600),
    ):
        assert agent.choose(context) == 0


def test_replay_updates_online_weights_but_not_evaluation(line):
    agent = NeuralPolicy(120, 6, seed=42, training=True)
    before = agent.export()
    for seed in range(4):
        agent.epsilon = 0.5
        simulate(line, Scenario(), "rl", seed, (2, 4), agent)
        agent.finish()
    assert agent.transitions == 4 * 16 * 2
    assert agent.updates > 0
    assert agent.export() != before
    assert all(parameter.grad is None for parameter in agent.target.parameters())
    evaluation = agent.evaluation_copy()
    frozen = evaluation.export()
    simulate(line, Scenario(), "rl", 99, (2, 4), evaluation)
    assert evaluation.export() == frozen
    assert evaluation.pending == {}
    assert evaluation.transitions == 0
    assert not hasattr(evaluation, "optimizer")


def test_terminal_transitions_are_not_bootstrapped():
    agent = NeuralPolicy(120, 6, training=True)
    reference = NeuralPolicy(120, 6, training=True)
    # The next-state values are deliberately huge; terminal targets must ignore them.
    with torch.no_grad():
        for p in agent.target.parameters():
            p.fill_(100)
    for _ in range(CONFIG["batch_size"]):
        agent.remember(
            np.zeros(8, np.float32), 0, 0, np.ones(8, np.float32), True, False
        )
        reference.remember(
            np.zeros(8, np.float32), 0, 0, np.ones(8, np.float32), True, False
        )
    assert agent.updates == 1
    assert all(torch.isfinite(p).all() for p in agent.net.parameters())
    assert agent.export() == reference.export()


def test_forced_zero_hold_is_respected_in_bootstrap():
    agent = NeuralPolicy(120, 6, training=True)
    with torch.no_grad():
        for net in (agent.net, agent.target):
            for p in net.parameters():
                p.zero_()
            net[-1].bias.copy_(torch.arange(6, dtype=torch.float32))
    before = agent.export()
    for _ in range(CONFIG["batch_size"]):
        agent.remember(
            np.zeros(8, np.float32), 0, 0, np.zeros(8, np.float32), False, False
        )
    assert agent.export() == before


def test_neural_training_and_json_roundtrip_are_reproducible(line, tmp_path):
    args = (line, Scenario(), (2, 4))
    a = learning.train(*args, tmp_path / "a.json", 3, 42, "neural")
    b = learning.train(*args, tmp_path / "b.json", 3, 42, "neural")
    assert a == b
    assert a["gradient_updates"] > 0
    assert a["parameter_count"] == 5126
    assert a["selected_episode"] in (0, 3)
    assert a["validation_score"] == max(x["score"] for x in a["validation"])
    assert json.loads((tmp_path / "a.json").read_text())["weights"] == a["weights"]
    agent, _ = learning.load(tmp_path / "a.json", *args, [42, 43], "neural")
    assert agent.export() == a["weights"]
    for seeds in (a["training_seeds"][:1], a["validation_seeds"][:1]):
        with pytest.raises(ValueError, match="overlap"):
            learning.load(tmp_path / "a.json", *args, seeds, "neural")
    with pytest.raises(ValueError, match="different calibration"):
        learning.load(tmp_path / "a.json", *args, [42], "contextual")


def test_weight_validation_rejects_bad_or_nonfinite_values():
    agent = NeuralPolicy(120, 6)
    with pytest.raises(ValueError, match="keys"):
        NeuralPolicy(120, 6, weights={})
    weights = agent.export()
    weights["0.bias"][0] = float("nan")
    with pytest.raises(ValueError, match="shape or values"):
        NeuralPolicy(120, 6, weights=weights)
