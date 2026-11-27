"""
Unit tests for sensitivity analysis and re-optimization.
"""

import pytest
from solver import solve_lp
from sensitivity import reoptimize_rhs, compute_rhs_sensitivity_curve, interpret_shadow_price


def test_shadow_price_and_reoptimization():
    """Verify that small RHS changes match the shadow price prediction on non-degenerate LP."""
    # Max Z = 40X1 + 30X2
    # s.t. 2X1 + X2 <= 100 (C1, binding, shadow price = 50/3 ~ 16.6667)
    #      X1 + 2X2 <= 80  (C2, binding, shadow price = 20/3 ~ 6.6667)
    # Without redundant/degenerate C3, basis remains stable for small perturbation
    c = [40.0, 30.0]
    constraints = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
    ]
    bounds = [(0.0, None), (0.0, None)]

    # Increase C1 RHS by 1 unit: 100 -> 101
    reopt = reoptimize_rhs(
        sense="maximize",
        c=c,
        constraints=constraints,
        bounds=bounds,
        constraint_index=0,
        new_rhs=101.0
    )
    assert reopt["base_success"] is True
    assert reopt["new_success"] is True
    
    # Shadow price for C1 is 50/3 ~ 16.6667
    assert pytest.approx(reopt["shadow_price"], rel=1e-3) == 16.6667
    assert pytest.approx(reopt["delta_objective"], rel=1e-3) == 16.6667
    assert reopt["linearity_holds"] is True


def test_sensitivity_curve_computation():
    """Verify the generation of the piecewise sensitivity curve."""
    c = [40.0, 30.0]
    constraints = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
    ]
    bounds = [(0.0, None), (0.0, None)]

    res_curve = compute_rhs_sensitivity_curve(
        sense="maximize",
        c=c,
        constraints=constraints,
        bounds=bounds,
        constraint_index=0,
        delta_range=10.0,
        steps=5
    )
    assert len(res_curve["rhs_values"]) == 5
    assert len(res_curve["obj_values"]) == 5
    # All tested points should be feasible
    assert all(s == "OPTIMAL" for s in res_curve["statuses"])


def test_sensitivity_curve_with_base_res():
    """Verify that compute_rhs_sensitivity_curve reuses pre-computed base_res without redundant solves."""
    c = [40.0, 30.0]
    constraints = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    base_res = solve_lp("maximize", c, constraints, bounds, ["X1", "X2"])

    res_curve = compute_rhs_sensitivity_curve(
        sense="maximize",
        c=c,
        constraints=constraints,
        bounds=bounds,
        constraint_index=0,
        delta_range=10.0,
        steps=5,
        var_names=["X1", "X2"],
        base_res=base_res
    )
    assert len(res_curve["rhs_values"]) == 5
    assert len(res_curve["obj_values"]) == 5
    assert all(s == "OPTIMAL" for s in res_curve["statuses"])
