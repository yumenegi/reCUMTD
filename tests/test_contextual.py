from dataclasses import replace

import numpy as np
import pytest

from sim import learning
from sim.contextual import ContextualPolicy
from sim.model import Scenario, simulate
from sim.policies import Context


def context():
    return Context(30_000, 29_700, 30_000, 600, (30_900,), load=15, stop_index=3)


def test_state_distinguishes_stops_time_and_load():
    c = context()
    assert ContextualPolicy.state(c) != ContextualPolicy.state(replace(c, stop_index=4))
    assert ContextualPolicy.state(c) != ContextualPolicy.state(
        replace(c, now=c.now + 10800)
    )
    assert ContextualPolicy.state(c) != ContextualPolicy.state(replace(c, load=60))


def test_reward_prices_holding_and_does_not_reward_overcorrection():
    c = context()
    assert ContextualPolicy.reward(c, 0) == 0
    assert ContextualPolicy.reward(c, 120) > 0
    assert ContextualPolicy.reward(c, 120) > ContextualPolicy.reward(
        replace(c, load=60), 120
    )
    balanced = replace(c, last_departure=c.now - 600, predictions=(c.now + 600,))
    assert ContextualPolicy.reward(balanced, 24) < 0


def test_evaluation_is_frozen_even_in_unvisited_states(line):
    agent = ContextualPolicy(120)
    simulate(line, Scenario(), "rl", 22, (2, 4), agent)
    assert agent.q == {}
    assert agent.pending == {}
    trained = ContextualPolicy(120, epsilon=0.5)
    simulate(line, Scenario(), "rl", 22, (2, 4), trained)
    trained.finish()
    evaluation = trained.evaluation_copy()
    before = evaluation.export()
    simulate(line, Scenario(), "rl", 23, (2, 4), evaluation)
    assert evaluation.export() == before
    assert trained.export() == before


def test_contextual_model_reproducible_validated_and_isolated(line, tmp_path):
    s = Scenario()
    a = learning.train(line, s, (2, 4), tmp_path / "a.json", 10, 42, "contextual")
    b = learning.train(line, s, (2, 4), tmp_path / "b.json", 10, 42, "contextual")
    assert a == b
    assert a["selected_episode"] in (0, 10)
    assert a["validation_score"] == max(x["score"] for x in a["validation"])
    assert len(a["training_variation"]) == 10
    assert any(x["demand_factor"] != 1 for x in a["training_variation"])
    agent, _ = learning.load(tmp_path / "a.json", line, s, (2, 4), [1, 2], "contextual")
    assert isinstance(agent, ContextualPolicy)
    for seeds in (a["training_seeds"][:1], a["validation_seeds"][:1]):
        with pytest.raises(ValueError, match="overlap"):
            learning.load(tmp_path / "a.json", line, s, (2, 4), seeds, "contextual")
    with pytest.raises(ValueError, match="different calibration"):
        learning.load(tmp_path / "a.json", line, s, (2, 4), [1], "legacy")


def test_no_predecessor_or_follower_means_no_contextual_hold():
    agent = ContextualPolicy(120, epsilon=1)
    c = context()
    assert agent.choose(replace(c, last_departure=None)) == 0
    assert agent.choose(replace(c, predictions=())) == 0


def test_training_variation_respects_fitted_peak_demand(line, tmp_path):
    line = {**line, "boarding_per_min": [0, 0.6, 29.9, 0.6, 0.3, 0]}
    scenario = Scenario()
    model = learning.train(
        line, scenario, (2, 4), tmp_path / "peak.json", 10, 42, "contextual"
    )
    factors = [row["demand_factor"] for row in model["training_variation"]]
    assert max(factors) < 1.01
    assert all(scenario.board_s * 29.9 * factor / 60 < 1 for factor in factors)


def test_invalid_contextual_table_fails():
    with pytest.raises(ValueError):
        ContextualPolicy(120, table={"bad": [np.nan] * 6})


def test_update_uses_realized_next_control_spacing():
    c = context()
    agents = [ContextualPolicy(120, seed=3, epsilon=0.1) for _ in range(2)]
    for agent in agents:
        seconds = agent.choose(c)
        agent.feedback(c, seconds)
    next_stop = replace(
        c, stop_index=6, last_departure=c.now - 600, predictions=(c.now + 600,)
    )
    agents[0].choose(next_stop)
    agents[1].choose(replace(next_stop, last_departure=c.now - 1080))
    state = ContextualPolicy.state(c)
    action = agents[0].pending[c.vehicle_index][1]
    assert agents[1].q[state][action] < agents[0].q[state][action]
