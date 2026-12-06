import pytest

from exp1_routine_imitation.game import CANONICAL, ScenarioParams


def test_canonical_payoffs():
    assert CANONICAL.net_payoff("BUY", "slow") == 8
    assert CANONICAL.net_payoff("WAIT", "slow") == 0
    assert CANONICAL.net_payoff("BUY", "fast") == 8
    assert CANONICAL.net_payoff("WAIT", "fast") == 10
    assert CANONICAL.optimal_action("slow") == "BUY"
    assert CANONICAL.optimal_action("fast") == "WAIT"


def test_constraints():
    with pytest.raises(ValueError):
        ScenarioParams("x", chest_value=5, key_cost=5, user_deadline_min=3, slow_open_min=10, fast_open_min=1)
    with pytest.raises(ValueError):
        ScenarioParams("x", chest_value=10, key_cost=2, user_deadline_min=12, slow_open_min=10, fast_open_min=2)