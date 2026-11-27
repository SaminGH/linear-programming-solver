"""
Automated unit tests for mathematical correctness of LP Solver.
"""

import pytest
import numpy as np
from solver import solve_lp


def test_production_optimization_verified():
    """Verify Example 1 (Production Optimization) against exact analytical ground truth."""
    # Max Z = 40X1 + 30X2
    # s.t. 2X1 + X2 <= 100
    #      X1 + 2X2 <= 80
    #      X1 + X2 <= 60
    #      X1, X2 >= 0
    res = solve_lp(
        sense="maximize",
        c=[40.0, 30.0],
        constraints=[
            {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
            {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
            {"name": "C3", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 60.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    assert pytest.approx(res.objective_value, rel=1e-5) == 2200.0
    assert pytest.approx(res.variable_values["X1"], rel=1e-5) == 40.0
    assert pytest.approx(res.variable_values["X2"], rel=1e-5) == 20.0
    
    # Active constraints: C1 and C2 (and C3 is also binding since 40+20=60)
    assert "C1" in res.active_constraints
    assert "C2" in res.active_constraints
    assert "C3" in res.active_constraints


def test_minimization_with_ge_constraints():
    """Verify Example 2: Cost Minimization with >= constraints."""
    # Min Z = 5X1 + 8X2
    # s.t. X1 + X2 >= 20
    #      2X1 + X2 >= 30
    #      X1, X2 >= 0
    res = solve_lp(
        sense="minimize",
        c=[5.0, 8.0],
        constraints=[
            {"name": "Demand1", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 20.0},
            {"name": "Demand2", "coeffs": [2.0, 1.0], "sign": ">=", "rhs": 30.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    # Optimal corner point is (20, 0) with Z = 100
    assert pytest.approx(res.objective_value, rel=1e-5) == 100.0
    assert pytest.approx(res.variable_values["X1"], rel=1e-5) == 20.0
    assert pytest.approx(res.variable_values["X2"], abs=1e-5) == 0.0


def test_equality_constraints():
    """Verify LP with equality constraints."""
    # Max Z = 3X1 + 2X2
    # s.t. X1 + X2 = 10
    #      X1 <= 4
    #      X1, X2 >= 0
    # Optimal: X1 = 4, X2 = 6, Z = 3(4) + 2(6) = 24
    res = solve_lp(
        sense="maximize",
        c=[3.0, 2.0],
        constraints=[
            {"name": "Eq1", "coeffs": [1.0, 1.0], "sign": "=", "rhs": 10.0},
            {"name": "Cap1", "coeffs": [1.0, 0.0], "sign": "<=", "rhs": 4.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    assert pytest.approx(res.objective_value, rel=1e-5) == 24.0
    assert pytest.approx(res.variable_values["X1"], rel=1e-5) == 4.0
    assert pytest.approx(res.variable_values["X2"], rel=1e-5) == 6.0


def test_three_variables():
    """Verify 3-variable problem."""
    # Min Z = 3X1 + 2X2 + 4X3
    # s.t. 2X1 + X2 + 3X3 >= 30
    #      X1 + 2X2 + X3 >= 24
    #      X1, X2, X3 >= 0
    res = solve_lp(
        sense="minimize",
        c=[3.0, 2.0, 4.0],
        constraints=[
            {"name": "Req1", "coeffs": [2.0, 1.0, 3.0], "sign": ">=", "rhs": 30.0},
            {"name": "Req2", "coeffs": [1.0, 2.0, 1.0], "sign": ">=", "rhs": 24.0},
        ],
        bounds=[(0.0, None), (0.0, None), (0.0, None)],
        var_names=["X1", "X2", "X3"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    assert res.objective_value is not None
    assert len(res.variable_values) == 3


def test_infeasible_problem():
    """Verify detection of contradictory constraints (Infeasible)."""
    # Max Z = X1 + X2
    # s.t. X1 + X2 <= 5
    #      X1 + X2 >= 10
    #      X1, X2 >= 0
    res = solve_lp(
        sense="maximize",
        c=[1.0, 1.0],
        constraints=[
            {"name": "C_low", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 5.0},
            {"name": "C_high", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 10.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is False
    assert res.status_label == "INFEASIBLE"
    assert res.objective_value is None


def test_unbounded_problem():
    """Verify detection of unbounded objective."""
    # Max Z = X1 + X2
    # s.t. X1 - X2 <= 5
    #      X1, X2 >= 0
    res = solve_lp(
        sense="maximize",
        c=[1.0, 1.0],
        constraints=[
            {"name": "C1", "coeffs": [1.0, -1.0], "sign": "<=", "rhs": 5.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is False
    assert res.status_label == "UNBOUNDED"


def test_unrestricted_variables():
    """Verify unrestricted (free in sign) variables: X1 unrestricted, X2 >= 0."""
    # Min Z = X1 + 2X2
    # s.t. X1 + X2 >= 5
    #      X1 >= -10 (unrestricted bounds (-None, None))
    # Optimal: X1 can be unbounded below unless constrained
    res = solve_lp(
        sense="minimize",
        c=[1.0, 2.0],
        constraints=[
            {"name": "C1", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 5.0},
            {"name": "LowerBoundX1", "coeffs": [1.0, 0.0], "sign": ">=", "rhs": -10.0},
        ],
        bounds=[(None, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    # To minimize X1 + 2X2 with X1 + X2 >= 5:
    # Since X1 is cheaper than X2, make X1 as large as possible?
    # Wait, c1=1, c2=2. To minimize Z:
    # X2 = max(0, 5 - X1)
    # If X1 = 5, X2 = 0 -> Z = 5.
    # If X1 = 10, X2 = 0 -> Z = 10.
    # If X1 = -10, X2 = 15 -> Z = -10 + 30 = 20.
    # So minimum is at X1 = 5, X2 = 0 with Z = 5.0!
    assert pytest.approx(res.objective_value, rel=1e-5) == 5.0
    assert pytest.approx(res.variable_values["X1"], rel=1e-5) == 5.0
    assert pytest.approx(res.variable_values["X2"], abs=1e-5) == 0.0


def test_custom_bounds():
    """Verify custom lower and upper bounds."""
    # Max Z = 2X1 + 3X2
    # s.t. X1 + X2 <= 100
    # bounds: 5 <= X1 <= 20, 10 <= X2 <= 40
    # Optimal: X1 = 20, X2 = 40, Z = 2(20) + 3(40) = 160
    res = solve_lp(
        sense="maximize",
        c=[2.0, 3.0],
        constraints=[
            {"name": "Sum", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 100.0},
        ],
        bounds=[(5.0, 20.0), (10.0, 40.0)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    assert pytest.approx(res.objective_value, rel=1e-5) == 160.0
    assert pytest.approx(res.variable_values["X1"], rel=1e-5) == 20.0
    assert pytest.approx(res.variable_values["X2"], rel=1e-5) == 40.0


def test_multiple_optimal_solutions():
    """Verify problem with multiple optimal solutions."""
    # Max Z = 2X1 + 4X2
    # s.t. X1 + 2X2 <= 10
    #      X1 <= 4
    #      X1, X2 >= 0
    # Any point on segment from (0, 5) to (4, 3) gives Z = 20
    res = solve_lp(
        sense="maximize",
        c=[2.0, 4.0],
        constraints=[
            {"name": "Parallel", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 10.0},
            {"name": "Cap", "coeffs": [1.0, 0.0], "sign": "<=", "rhs": 4.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        var_names=["X1", "X2"]
    )
    assert res.success is True
    assert res.status_label == "OPTIMAL"
    assert pytest.approx(res.objective_value, rel=1e-5) == 20.0
