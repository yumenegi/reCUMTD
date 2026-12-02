import numpy as np
import pytest

from sim.model import Scenario, binomial_quantile, dwell, poisson_quantile, simulate
from sim.policies import POLICIES


@pytest.mark.parametrize("policy", [p for p in POLICIES if p != "rl"])
def test_capacity_passenger_conservation_and_no_overtaking(line, policy):
    scenario = Scenario(capacity=20, demand_scale=3, max_hold_s=90)
    r = simulate(line, scenario, policy, 23, (2, 4))
    assert np.all(r.loads >= 0)
    assert np.all(r.loads <= scenario.capacity + 1e-9)
    np.testing.assert_allclose(
        r.loads[:, 1:], r.loads[:, :-1] + r.boards[:, 1:] - r.alights[:, 1:], atol=1e-9
    )
    assert np.all(r.loads[:, -1] == 0)
    assert np.all(r.arrivals[1:, 1:] >= r.departures[:-1, 1:] + scenario.clearance_s)
    assert np.all(r.queues >= 0)
    assert np.all(r.holds <= scenario.max_hold_s)
    assert r.metrics()["n_headways"] == 12


def test_reproducibility_and_paired_dispatch(line):
    scenario = Scenario()
    a = simulate(line, scenario, "none", 10, (2,))
    b = simulate(line, scenario, "none", 10, (2,))
    c = simulate(line, scenario, "headway", 10, (2,))
    np.testing.assert_array_equal(a.departures, b.departures)
    np.testing.assert_array_equal(a.departures[:, 0], c.departures[:, 0])
    assert not a.holds.any()
    # Neither downstream policy nor prediction lookup can change upstream events.
    np.testing.assert_array_equal(a.departures[:, :2], c.departures[:, :2])


@pytest.mark.parametrize("queue,residual", [(1, 50), (10, 11), (100, 10)])
def test_dwell_capacity_cases_and_queue_mass_balance(queue, residual):
    s = Scenario()
    duration, board, remaining = dwell(queue, 2, residual, 0.1, s)
    assert 0 <= board <= residual
    assert remaining >= 0
    assert remaining == pytest.approx(queue + 0.1 * duration - board)
    assert duration == pytest.approx(s.door_s + s.alight_s * 2 + s.board_s * board)


def test_regular_headways_have_half_headway_wait(line):
    s = Scenario(demand_scale=0, door_s=0, alight_s=0, board_s=0)
    line["dispatch"] = {"mean_s": 0, "sd_s": 0, "rho": 0}
    line["segment_low_s"] = line["segment_high_s"] = line["segment_mode_s"]
    r = simulate(line, s, "none", 4, (2,))
    # Degenerate triangular distributions are widened by 0.01s by the engine.
    assert r.metrics()["random_arrival_wait_s"] == pytest.approx(300, abs=0.01)
    assert r.metrics()["cv_h"] < 0.001


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity": 0},
        {"demand_scale": -1},
        {"alpha": 2},
        {"travel_scale": 0},
        {"seats": 0},
        {"max_hold_s": float("nan")},
    ],
)
def test_invalid_scenarios_fail_early(kwargs):
    with pytest.raises(ValueError):
        Scenario(**kwargs)


def test_large_distribution_quantiles_do_not_underflow_or_randomize():
    assert binomial_quantile(0.5, 2000, 0.5) == 1000
    assert binomial_quantile(0, 2000, 0.5) == 0
    uniforms = np.linspace(0.001, 0.999, 100)
    poisson = [poisson_quantile(u, 1000) for u in uniforms]
    binomial = [binomial_quantile(u, 2000, 0.5) for u in uniforms]
    assert poisson == sorted(poisson)
    assert binomial == sorted(binomial)
    assert poisson_quantile(0.5, 1000) == 1000


def test_excessive_demand_fails_before_simulating(line):
    with pytest.raises(ValueError):
        simulate(line, Scenario(demand_scale=100), "none", 1, (2,))


def test_dispatch_offsets_are_stationary_and_correlated():
    from sim.model import dispatch_offsets

    rng = np.random.default_rng(0)
    x = dispatch_offsets({"mean_s": 20, "sd_s": 100, "rho": 0.6}, rng, 200_000)
    assert x.mean() == pytest.approx(20, abs=2)
    assert x.std() == pytest.approx(100, rel=0.02)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(0.6, abs=0.01)
