"""
Unit tests for PDF and CSV report generation.
"""

import pytest
from solver import solve_lp
from report_generator import generate_pdf_report, generate_csv_report


def test_pdf_and_csv_generation():
    """Verify that PDF and CSV reports generate valid non-empty byte and string streams."""
    c = [40.0, 30.0]
    constraints = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    var_names = ["X1", "X2"]

    res = solve_lp("maximize", c, constraints, bounds, var_names)

    # 1. Test CSV
    csv_out = generate_csv_report(res, c, constraints, bounds, var_names)
    assert isinstance(csv_out, str)
    assert "OPTIMAL" in csv_out
    assert "2200" in csv_out
    assert "C1" in csv_out

    # 2. Test PDF in English
    pdf_en = generate_pdf_report(res, c, constraints, bounds, var_names, language="en")
    assert isinstance(pdf_en, bytes)
    assert len(pdf_en) > 1000
    assert pdf_en[:4] == b"%PDF"

    # 3. Test PDF in Persian mode (falls back cleanly)
    pdf_fa = generate_pdf_report(res, c, constraints, bounds, var_names, language="fa")
    assert isinstance(pdf_fa, bytes)
    assert len(pdf_fa) > 1000
    assert pdf_fa[:4] == b"%PDF"


def test_non_optimal_pdf_report():
    """Verify that PDF generation handles infeasible problems without fabricating solutions."""
    c = [1.0, 1.0]
    constraints = [
        {"name": "C1", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 5.0},
        {"name": "C2", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 10.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    var_names = ["X1", "X2"]

    res = solve_lp("maximize", c, constraints, bounds, var_names)
    assert res.success is False

    pdf_bytes = generate_pdf_report(res, c, constraints, bounds, var_names)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes[:4] == b"%PDF"
