"""
Unit tests for graphical visualization and feasible polygon geometry.
"""

import pytest
from visualization import compute_feasible_polygon, determine_plot_bounds, create_matplotlib_plot


def test_bounded_feasible_region():
    """Verify polygon computation for bounded feasible region."""
    constraints = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
        {"name": "C3", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 60.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    plot_bounds = (0.0, 100.0, 0.0, 100.0)

    poly, corner_pts = compute_feasible_polygon(constraints, bounds, plot_bounds)
    assert len(poly) >= 3
    # Known corner points: (0, 0), (50, 0), (40, 20), (0, 40)
    pts_set = [(round(p[0], 2), round(p[1], 2)) for p in corner_pts]
    assert (0.0, 0.0) in pts_set
    assert (50.0, 0.0) in pts_set
    assert (40.0, 20.0) in pts_set
    assert (0.0, 40.0) in pts_set


def test_infeasible_region():
    """Verify that an infeasible set of constraints yields an empty polygon."""
    constraints = [
        {"name": "C1", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 5.0},
        {"name": "C2", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 10.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    plot_bounds = (0.0, 20.0, 0.0, 20.0)

    poly, corner_pts = compute_feasible_polygon(constraints, bounds, plot_bounds)
    assert len(poly) == 0
    assert len(corner_pts) == 0


def test_vertical_constraint():
    """Verify handling of a vertical boundary line (a2 == 0)."""
    constraints = [
        {"name": "Vertical", "coeffs": [1.0, 0.0], "sign": "<=", "rhs": 15.0},
        {"name": "Horizontal", "coeffs": [0.0, 1.0], "sign": "<=", "rhs": 25.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    plot_bounds = (0.0, 30.0, 0.0, 30.0)

    poly, corner_pts = compute_feasible_polygon(constraints, bounds, plot_bounds)
    pts_set = [(round(p[0], 2), round(p[1], 2)) for p in corner_pts]
    assert (0.0, 0.0) in pts_set
    assert (15.0, 0.0) in pts_set
    assert (15.0, 25.0) in pts_set
    assert (0.0, 25.0) in pts_set


def test_equality_constraint():
    """Verify handling of equality constraint (feasible region is line segment)."""
    constraints = [
        {"name": "Equality", "coeffs": [1.0, 1.0], "sign": "=", "rhs": 10.0},
        {"name": "Cap", "coeffs": [1.0, 0.0], "sign": "<=", "rhs": 4.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    plot_bounds = (0.0, 15.0, 0.0, 15.0)

    poly, corner_pts = compute_feasible_polygon(constraints, bounds, plot_bounds)
    # The segment between (0, 10) and (4, 6)
    assert len(corner_pts) >= 2
    pts_set = [(round(p[0], 2), round(p[1], 2)) for p in corner_pts]
    assert (0.0, 10.0) in pts_set
    assert (4.0, 6.0) in pts_set


def test_unbounded_region_plot_bounds():
    """Verify unbounded feasible region calculation within window."""
    constraints = [
        {"name": "UnboundedHalfplane", "coeffs": [1.0, -1.0], "sign": "<=", "rhs": 5.0},
    ]
    bounds = [(0.0, None), (0.0, None)]
    xmin, xmax, ymin, ymax = determine_plot_bounds(constraints, bounds)
    assert xmax > xmin
    assert ymax > ymin

    poly, corner_pts = compute_feasible_polygon(constraints, bounds, (xmin, xmax, ymin, ymax))
    assert len(poly) >= 3


def test_matplotlib_figure_generation():
    """Verify that create_matplotlib_plot returns a valid Figure without errors."""
    fig = create_matplotlib_plot(
        sense="maximize",
        c=[40.0, 30.0],
        constraints=[
            {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        ],
        bounds=[(0.0, None), (0.0, None)],
        optimal_point=(40.0, 20.0),
        optimal_obj=2200.0
    )
    assert fig is not None


def test_plot_bounds_high_lower_bound_guarantee():
    """Verify that determine_plot_bounds strictly guarantees xmax > xmin and ymax > ymin even with high lower bounds."""
    bounds = [(50.0, None), (50.0, None)]
    constraints = [{'name': 'C1', 'coeffs': [-1.0, 0.0], 'sign': '<=', 'rhs': -50.0}]
    xmin, xmax, ymin, ymax = determine_plot_bounds(constraints, bounds)
    assert xmax > xmin
    assert ymax > ymin
    assert xmin == 50.0
    assert ymin == 50.0


def test_collinear_feasible_region_segment():
    """Verify that equality constraints with collinear vertices collapse into 2 segment endpoints."""
    constraints = [
        {"name": "Eq", "coeffs": [1.0, 1.0], "sign": "=", "rhs": 10.0},
    ]
    bounds = [(0.0, 10.0), (0.0, 10.0)]
    poly, corner_pts = compute_feasible_polygon(constraints, bounds, (0.0, 15.0, 0.0, 15.0))
    # Collinear points on equality line must return segment endpoints (length <= 2), not degenerated polygon
    assert len(poly) <= 2


def test_precomputed_bounds_and_polygon_pass_through():
    """Verify create_matplotlib_plot and create_plotly_figure accept precomputed bounds and polygon."""
    from visualization import create_plotly_figure
    constraints = [{"name": "C1", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 10.0}]
    bounds = [(0.0, None), (0.0, None)]
    plot_bounds = (0.0, 20.0, 0.0, 20.0)
    poly, corners = compute_feasible_polygon(constraints, bounds, plot_bounds)
    fig_mpl = create_matplotlib_plot(
        "maximize", [1.0, 1.0], constraints, bounds,
        plot_bounds=plot_bounds, poly_vertices=poly, corner_points=corners
    )
    assert fig_mpl is not None
    import matplotlib.pyplot as plt
    plt.close(fig_mpl)

    fig_plotly = create_plotly_figure(
        "maximize", [1.0, 1.0], constraints, bounds,
        plot_bounds=plot_bounds, poly_vertices=poly, corner_points=corners
    )
    assert fig_plotly is not None
