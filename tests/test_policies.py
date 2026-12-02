import pytest

from sim.policies import Context, hold


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("none", 0),
        ("schedule", 100),
        ("headway", 200),
        ("daganzo", 110),
        ("xuan", 60),
        ("bartholdi", 400),
        ("daganzo-pilachowski", 210),
        ("berrebi", 200),
    ],
)
def test_table_two_equations(policy, expected):
    c = Context(
        now=1000,
        last_departure=600,
        scheduled=1100,
        target=600,
        predictions=(1800, 2500),
    )
    assert hold(policy, c, 0.5, 0.05, 1000) == pytest.approx(expected)


def test_hybrid_switches_only_at_main_control():
    for main in (False, True):
        c = Context(1000, 600, 1100, 600, (1800,), main)
        for hybrid, primary in [("hybrid-1", "bartholdi"), ("hybrid-2", "berrebi")]:
            expected = primary if main else "daganzo-pilachowski"
            assert hold(hybrid, c, 0.5, 0.05, 1000) == hold(
                expected, c, 0.5, 0.05, 1000
            )


def test_caps_and_finite_horizon():
    c = Context(1000, 990, 1100, 600, (5000,))
    assert hold("headway", c, 0.5, 0.05, 120) == 120
    assert hold("schedule", Context(1000, 600, 900, 600), 0.5, 0.05, 120) == 0
    assert hold("berrebi", Context(1000, 600, 1100, 600), 0.5, 0.05, 120) == 0


def test_unknown_policy_is_rejected_even_without_a_predecessor():
    with pytest.raises(ValueError, match="unknown"):
        hold("not-a-policy", Context(1000, None, 1100, 600), 0.5, 0.05, 120)
