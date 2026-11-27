"""
Unit tests for input validation module.
"""

import pytest
from validation import validate_lp_inputs, ValidationError, validate_bounds


def test_empty_objective_fails():
    is_valid, errors, data = validate_lp_inputs("maximize", [], [])
    assert is_valid is False
    assert any("coefficients cannot be empty" in e for e in errors)


def test_invalid_sense_fails():
    is_valid, errors, data = validate_lp_inputs("optimize_random", [1.0, 2.0], [])
    assert is_valid is False
    assert any("Invalid optimization sense" in e for e in errors)


def test_lower_bound_greater_than_upper_bound():
    is_valid, errors, data = validate_lp_inputs(
        "maximize",
        [1.0, 1.0],
        [],
        bounds=[(10.0, 5.0), (0.0, None)]  # lb=10 > ub=5
    )
    assert is_valid is False
    assert any("cannot be greater than upper bound" in e for e in errors)


def test_dimension_mismatch_in_constraints():
    is_valid, errors, data = validate_lp_inputs(
        "maximize",
        [1.0, 2.0],  # 2 variables
        [{"name": "C1", "coeffs": [1.0, 2.0, 3.0], "sign": "<=", "rhs": 10.0}]  # 3 coeffs
    )
    assert is_valid is False
    assert any("Expected 2 coefficients, got 3" in e for e in errors)


def test_invalid_constraint_sign():
    is_valid, errors, data = validate_lp_inputs(
        "maximize",
        [1.0, 2.0],
        [{"name": "C1", "coeffs": [1.0, 2.0], "sign": "~=", "rhs": 10.0}]
    )
    assert is_valid is False
    assert any("Unsupported constraint sign" in e for e in errors)


def test_valid_problem_passes():
    is_valid, errors, data = validate_lp_inputs(
        "maximize",
        [40.0, 30.0],
        [{"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0}],
        bounds=[(0.0, None), (0.0, None)]
    )
    assert is_valid is True
    assert len(errors) == 0
    assert data["num_vars"] == 2
