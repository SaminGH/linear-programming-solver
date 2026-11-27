"""
Feasible region, constraint lines, and optimal point visualization for 2-variable LP problems.
Supports both static Matplotlib figures (for PDF reports/display) and interactive Plotly figures.
"""

import os
import tempfile
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for servers, Streamlit, and CI
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.spatial import ConvexHull
import plotly.graph_objects as go


def compute_line_intersection(
    a1: float, b1: float, c1: float,
    a2: float, b2: float, c2: float,
    tol: float = 1e-9
) -> Optional[Tuple[float, float]]:
    """
    Compute intersection between two lines:
    a1*x + b1*y = c1
    a2*x + b2*y = c2
    Returns (x, y) or None if lines are parallel.
    """
    det = a1 * b2 - a2 * b1
    if abs(det) < tol:
        return None
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return (float(x), float(y))


def is_point_feasible(
    x: float,
    y: float,
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    tol: float = 1e-5
) -> bool:
    """Check if point (x, y) satisfies all constraints and variable bounds."""
    # Check variable bounds
    lb_x, ub_x = bounds[0]
    lb_y, ub_y = bounds[1]

    if lb_x is not None and x < lb_x - tol:
        return False
    if ub_x is not None and x > ub_x + tol:
        return False
    if lb_y is not None and y < lb_y - tol:
        return False
    if ub_y is not None and y > ub_y + tol:
        return False

    # Check linear constraints
    for con in constraints:
        coeffs = con["coeffs"]
        sign = con["sign"]
        rhs = con["rhs"]

        val = coeffs[0] * x + coeffs[1] * y
        if sign == "<=" and val > rhs + tol:
            return False
        elif sign == ">=" and val < rhs - tol:
            return False
        elif sign == "=" and abs(val - rhs) > tol:
            return False

    return True


def determine_plot_bounds(
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    optimal_point: Optional[Tuple[float, float]] = None
) -> Tuple[float, float, float, float]:
    """
    Determine appropriate [xmin, xmax, ymin, ymax] for plotting.
    Guarantees xmax > xmin and ymax > ymin even with custom or negative bounds.
    """
    lb_x, ub_x = bounds[0]
    lb_y, ub_y = bounds[1]

    xmin = lb_x if (lb_x is not None and lb_x > -500) else 0.0
    ymin = lb_y if (lb_y is not None and lb_y > -500) else 0.0

    candidate_x = [xmin, xmin + 10.0, 10.0]
    candidate_y = [ymin, ymin + 10.0, 10.0]

    if ub_x is not None:
        candidate_x.append(ub_x)
    if ub_y is not None:
        candidate_y.append(ub_y)

    if optimal_point is not None:
        candidate_x.append(optimal_point[0])
        candidate_y.append(optimal_point[1])

    # Add axis intercepts from constraints
    for con in constraints:
        a1, a2 = con["coeffs"][0], con["coeffs"][1]
        b = con["rhs"]
        if abs(a1) > 1e-7:
            x_int = b / a1
            if -500 <= x_int <= 1000:
                candidate_x.append(x_int)
        if abs(a2) > 1e-7:
            y_int = b / a2
            if -500 <= y_int <= 1000:
                candidate_y.append(y_int)

    # Filter candidates strictly above lower bounds
    pos_x = [v for v in candidate_x if v > xmin]
    pos_y = [v for v in candidate_y if v > ymin]

    max_x = max(pos_x) if pos_x else (xmin + 10.0)
    max_y = max(pos_y) if pos_y else (ymin + 10.0)

    # Upper limits with margin
    if ub_x is not None:
        xmax = max(ub_x, xmin + 1.0)
    else:
        xmax = max(max_x * 1.3 + 1.0, xmin + 5.0)

    if ub_y is not None:
        ymax = max(ub_y, ymin + 1.0)
    else:
        ymax = max(max_y * 1.3 + 1.0, ymin + 5.0)

    # Adjust lower bounds if negative candidates exist and unrestricted
    if lb_x is None and any(v < 0 for v in candidate_x):
        xmin = min(-5.0, min(candidate_x) * 1.2)
    elif lb_x is not None and lb_x < 0:
        xmin = lb_x * 1.1

    if lb_y is None and any(v < 0 for v in candidate_y):
        ymin = min(-5.0, min(candidate_y) * 1.2)
    elif lb_y is not None and lb_y < 0:
        ymin = lb_y * 1.1

    # Absolute guarantee: xmax > xmin and ymax > ymin
    if xmax <= xmin:
        xmax = xmin + 10.0
    if ymax <= ymin:
        ymax = ymin + 10.0

    return float(xmin), float(xmax), float(ymin), float(ymax)


def polygon_area(pts: List[Tuple[float, float]]) -> float:
    """Compute 2D polygon area using Shoelace formula."""
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) / 2.0


def compute_feasible_polygon(
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    plot_bounds: Tuple[float, float, float, float],
    tol: float = 1e-5
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Compute vertices of feasible region within plot bounds, and true LP corner points.
    Returns:
        (ordered_polygon_vertices, true_feasible_corner_points)
    """
    xmin, xmax, ymin, ymax = plot_bounds

    # 1. Real boundary lines from constraints and explicit finite variable bounds
    real_lines: List[Tuple[float, float, float, str]] = []
    for con in constraints:
        real_lines.append((con["coeffs"][0], con["coeffs"][1], con["rhs"], con.get("name", "C")))

    lb_x, ub_x = bounds[0]
    lb_y, ub_y = bounds[1]

    if lb_x is not None:
        real_lines.append((1.0, 0.0, lb_x, "Bound X1 >= lb"))
    if ub_x is not None:
        real_lines.append((1.0, 0.0, ub_x, "Bound X1 <= ub"))
    if lb_y is not None:
        real_lines.append((0.0, 1.0, lb_y, "Bound X2 >= lb"))
    if ub_y is not None:
        real_lines.append((0.0, 1.0, ub_y, "Bound X2 <= ub"))

    # Compute true corner points (intersections of real problem lines only)
    true_corner_points: List[Tuple[float, float]] = []
    n_real = len(real_lines)
    for i in range(n_real):
        for j in range(i + 1, n_real):
            pt = compute_line_intersection(
                real_lines[i][0], real_lines[i][1], real_lines[i][2],
                real_lines[j][0], real_lines[j][1], real_lines[j][2]
            )
            if pt is not None:
                x, y = pt
                if is_point_feasible(x, y, constraints, bounds, tol=tol):
                    # Check deduplication
                    if not any((x - cx) ** 2 + (y - cy) ** 2 < 1e-8 for cx, cy in true_corner_points):
                        true_corner_points.append((round(x, 6), round(y, 6)))

    # 2. Polygon rendering lines (real lines + viewing window bounding box clip lines)
    all_lines = list(real_lines)
    all_lines.append((1.0, 0.0, xmin, "Clip Left"))
    all_lines.append((1.0, 0.0, xmax, "Clip Right"))
    all_lines.append((0.0, 1.0, ymin, "Clip Bottom"))
    all_lines.append((0.0, 1.0, ymax, "Clip Top"))

    raw_poly_points: List[Tuple[float, float]] = []
    n_all = len(all_lines)
    for i in range(n_all):
        for j in range(i + 1, n_all):
            pt = compute_line_intersection(
                all_lines[i][0], all_lines[i][1], all_lines[i][2],
                all_lines[j][0], all_lines[j][1], all_lines[j][2]
            )
            if pt is not None:
                x, y = pt
                # Must be feasible and inside plot window
                if (xmin - tol <= x <= xmax + tol) and (ymin - tol <= y <= ymax + tol):
                    if is_point_feasible(x, y, constraints, bounds, tol=tol):
                        if not any((x - px) ** 2 + (y - py) ** 2 < 1e-8 for px, py in raw_poly_points):
                            raw_poly_points.append((round(x, 6), round(y, 6)))

    if not raw_poly_points:
        return [], true_corner_points

    if len(raw_poly_points) < 3:
        return raw_poly_points, true_corner_points

    # Order vertices using Convex Hull
    pts_array = np.array(raw_poly_points)
    try:
        hull = ConvexHull(pts_array)
        ordered_poly = [raw_poly_points[idx] for idx in hull.vertices]
    except Exception:
        # Fallback to polar angle ordering around centroid
        centroid_x = np.mean([p[0] for p in raw_poly_points])
        centroid_y = np.mean([p[1] for p in raw_poly_points])
        ordered_poly = sorted(
            raw_poly_points,
            key=lambda p: np.arctan2(p[1] - centroid_y, p[0] - centroid_x)
        )

    # Check for collinearity (zero-area degenerated polygon)
    if polygon_area(ordered_poly) < 1e-6:
        # Reduce collinear points to extreme segment endpoints
        sorted_by_coords = sorted(ordered_poly, key=lambda p: (p[0], p[1]))
        ordered_poly = [sorted_by_coords[0], sorted_by_coords[-1]]

    return ordered_poly, true_corner_points


def create_matplotlib_plot(
    sense: str,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    optimal_point: Optional[Tuple[float, float]] = None,
    optimal_obj: Optional[float] = None,
    var_names: Optional[List[str]] = None,
    title: str = "Linear Programming Graphical Solution",
    plot_bounds: Optional[Tuple[float, float, float, float]] = None,
    poly_vertices: Optional[List[Tuple[float, float]]] = None,
    corner_points: Optional[List[Tuple[float, float]]] = None,
) -> plt.Figure:
    """Generate publication-quality 2D Matplotlib figure."""
    v1 = var_names[0] if var_names and len(var_names) > 0 else "X1"
    v2 = var_names[1] if var_names and len(var_names) > 1 else "X2"

    if plot_bounds is None:
        xmin, xmax, ymin, ymax = determine_plot_bounds(constraints, bounds, optimal_point)
    else:
        xmin, xmax, ymin, ymax = plot_bounds

    if poly_vertices is None or corner_points is None:
        poly_vertices, corner_points = compute_feasible_polygon(
            constraints, bounds, (xmin, xmax, ymin, ymax)
        )

    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=120)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

    x_vals = np.linspace(xmin, xmax, 400)

    # 1. Plot constraint lines
    for idx, con in enumerate(constraints):
        a1, a2 = con["coeffs"][0], con["coeffs"][1]
        b = con["rhs"]
        c_name = con.get("name", f"C{idx+1}")
        sign = con["sign"]
        color = palette[idx % len(palette)]

        label_str = f"{c_name}: {a1:g}{v1} + {a2:g}{v2} {sign} {b:g}"

        if abs(a2) > 1e-7:
            y_line = (b - a1 * x_vals) / a2
            valid = (y_line >= ymin - 10) & (y_line <= ymax + 10)
            if np.any(valid):
                ax.plot(x_vals[valid], y_line[valid], label=label_str, color=color, linewidth=2.0)
        elif abs(a1) > 1e-7:
            # Vertical line
            x_line = b / a1
            if xmin - 5 <= x_line <= xmax + 5:
                ax.axvline(x=x_line, label=label_str, color=color, linewidth=2.0)

    # 2. Draw variable bounds if non-zero
    lb_x, ub_x = bounds[0]
    lb_y, ub_y = bounds[1]
    if lb_x is not None and lb_x != 0:
        ax.axvline(x=lb_x, color="gray", linestyle="--", alpha=0.7, label=f"{v1} >= {lb_x}")
    if ub_x is not None:
        ax.axvline(x=ub_x, color="gray", linestyle="--", alpha=0.7, label=f"{v1} <= {ub_x}")
    if lb_y is not None and lb_y != 0:
        ax.axhline(y=lb_y, color="gray", linestyle="--", alpha=0.7, label=f"{v2} >= {lb_y}")
    if ub_y is not None:
        ax.axhline(y=ub_y, color="gray", linestyle="--", alpha=0.7, label=f"{v2} <= {ub_y}")

    # 3. Shade feasible region
    if len(poly_vertices) >= 3:
        polygon_patch = patches.Polygon(
            poly_vertices,
            closed=True,
            facecolor="#2ecc71",
            alpha=0.35,
            edgecolor="#27ae60",
            linewidth=2,
            hatch="//",
            label="Feasible Region"
        )
        ax.add_patch(polygon_patch)
    elif len(poly_vertices) == 2:
        # Line segment
        pts = np.array(poly_vertices)
        ax.plot(pts[:, 0], pts[:, 1], color="#27ae60", linewidth=4, label="Feasible Segment")
    elif len(poly_vertices) == 1:
        ax.plot(poly_vertices[0][0], poly_vertices[0][1], "o", color="#27ae60", markersize=10, label="Single Feasible Point")

    # 4. Mark true corner points
    for pt in corner_points:
        ax.plot(pt[0], pt[1], "ko", markersize=5, zorder=4)
        ax.annotate(
            f"({pt[0]:.2g}, {pt[1]:.2g})",
            xy=pt,
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7)
        )

    # 5. Objective line passing through optimal point
    if optimal_point is not None and len(c) >= 2:
        c1, c2 = c[0], c[1]
        x_opt, y_opt = optimal_point
        z_val = optimal_obj if optimal_obj is not None else (c1 * x_opt + c2 * y_opt)

        if abs(c2) > 1e-7:
            y_obj = (z_val - c1 * x_vals) / c2
            valid_obj = (y_obj >= ymin - 10) & (y_obj <= ymax + 10)
            if np.any(valid_obj):
                ax.plot(
                    x_vals[valid_obj], y_obj[valid_obj],
                    color="#e74c3c", linestyle="--", linewidth=2.5,
                    label=f"Objective Z={z_val:g}"
                )
        elif abs(c1) > 1e-7:
            x_obj = z_val / c1
            ax.axvline(x=x_obj, color="#e74c3c", linestyle="--", linewidth=2.5, label=f"Objective Z={z_val:g}")

        # Mark optimal point with star
        ax.plot(
            x_opt, y_opt,
            marker="*", markersize=16, color="#f1c40f", markeredgecolor="#d35400", markeredgewidth=1.5,
            zorder=6, label=f"Optimal ({x_opt:.2g}, {y_opt:.2g})"
        )

        # Draw objective gradient arrow
        grad_len = 0.15 * max(xmax - xmin, ymax - ymin)
        norm = np.hypot(c1, c2)
        if norm > 1e-7:
            dx = (c1 / norm) * grad_len * (1 if sense.lower().startswith("max") else -1)
            dy = (c2 / norm) * grad_len * (1 if sense.lower().startswith("max") else -1)
            ax.annotate(
                "",
                xy=(x_opt + dx, y_opt + dy),
                xytext=(x_opt, y_opt),
                arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", arrowstyle="->", lw=2)
            )

    # Styling
    ax.axhline(0, color="black", linewidth=1.2, alpha=0.8)
    ax.axvline(0, color="black", linewidth=1.2, alpha=0.8)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(v1, fontsize=12, fontweight="bold")
    ax.set_ylabel(v2, fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    return fig


def create_plotly_figure(
    sense: str,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    optimal_point: Optional[Tuple[float, float]] = None,
    optimal_obj: Optional[float] = None,
    var_names: Optional[List[str]] = None,
    title: str = "Linear Programming Feasible Region",
    plot_bounds: Optional[Tuple[float, float, float, float]] = None,
    poly_vertices: Optional[List[Tuple[float, float]]] = None,
    corner_points: Optional[List[Tuple[float, float]]] = None,
) -> go.Figure:
    """Generate rich interactive Plotly figure with tooltips and zoom."""
    v1 = var_names[0] if var_names and len(var_names) > 0 else "X1"
    v2 = var_names[1] if var_names and len(var_names) > 1 else "X2"

    if plot_bounds is None:
        xmin, xmax, ymin, ymax = determine_plot_bounds(constraints, bounds, optimal_point)
    else:
        xmin, xmax, ymin, ymax = plot_bounds

    if poly_vertices is None or corner_points is None:
        poly_vertices, corner_points = compute_feasible_polygon(
            constraints, bounds, (xmin, xmax, ymin, ymax)
        )

    fig = go.Figure()
    x_vals = np.linspace(xmin, xmax, 250)

    # 1. Feasible region shading
    if len(poly_vertices) >= 3:
        px = [p[0] for p in poly_vertices] + [poly_vertices[0][0]]
        py = [p[1] for p in poly_vertices] + [poly_vertices[0][1]]
        fig.add_trace(go.Scatter(
            x=px, y=py,
            fill="toself",
            fillcolor="rgba(46, 204, 113, 0.35)",
            line=dict(color="rgba(39, 174, 96, 0.8)", width=2),
            name="Feasible Region",
            hoverinfo="name"
        ))
    elif len(poly_vertices) == 2:
        # Feasible line segment (equality constraints)
        fig.add_trace(go.Scatter(
            x=[poly_vertices[0][0], poly_vertices[1][0]],
            y=[poly_vertices[0][1], poly_vertices[1][1]],
            mode="lines",
            line=dict(color="rgba(39, 174, 96, 0.95)", width=5),
            name="Feasible Segment",
            hoverinfo="name"
        ))
    elif len(poly_vertices) == 1:
        # Single point feasible set
        fig.add_trace(go.Scatter(
            x=[poly_vertices[0][0]],
            y=[poly_vertices[0][1]],
            mode="markers",
            marker=dict(size=12, color="#27ae60"),
            name="Feasible Point",
            hoverinfo="name"
        ))

    # 2. Constraint lines
    for idx, con in enumerate(constraints):
        a1, a2 = con["coeffs"][0], con["coeffs"][1]
        b = con["rhs"]
        c_name = con.get("name", f"C{idx+1}")
        sign = con["sign"]

        if abs(a2) > 1e-7:
            y_line = (b - a1 * x_vals) / a2
            valid = (y_line >= ymin - 10) & (y_line <= ymax + 10)
            if np.any(valid):
                fig.add_trace(go.Scatter(
                    x=x_vals[valid], y=y_line[valid],
                    mode="lines",
                    name=f"{c_name}: {a1:g}{v1}+{a2:g}{v2} {sign} {b:g}",
                    line=dict(width=2),
                    hovertemplate=f"<b>{c_name}</b><br>{v1}: %{{x:.2f}}<br>{v2}: %{{y:.2f}}<extra></extra>"
                ))
        elif abs(a1) > 1e-7:
            x_line = b / a1
            fig.add_trace(go.Scatter(
                x=[x_line, x_line], y=[ymin, ymax],
                mode="lines",
                name=f"{c_name}: {v1} {sign} {b/a1:g}",
                line=dict(width=2),
                hovertemplate=f"<b>{c_name}</b>: {v1}={x_line:.2f}<extra></extra>"
            ))

    # 3. Corner points
    if corner_points:
        cx = [p[0] for p in corner_points]
        cy = [p[1] for p in corner_points]
        fig.add_trace(go.Scatter(
            x=cx, y=cy,
            mode="markers",
            marker=dict(size=8, color="#2c3e50"),
            name="Corner Points",
            hovertemplate=f"<b>Corner Point</b><br>{v1}: %{{x:.3f}}<br>{v2}: %{{y:.3f}}<extra></extra>"
        ))

    # 4. Optimal point and objective line
    if optimal_point is not None:
        xo, yo = optimal_point
        zo = optimal_obj if optimal_obj is not None else (c[0] * xo + c[1] * yo)

        if len(c) >= 2:
            c1, c2 = c[0], c[1]
            if abs(c2) > 1e-7:
                y_obj = (zo - c1 * x_vals) / c2
                valid_obj = (y_obj >= ymin - 10) & (y_obj <= ymax + 10)
                if np.any(valid_obj):
                    fig.add_trace(go.Scatter(
                        x=x_vals[valid_obj], y=y_obj[valid_obj],
                        mode="lines",
                        line=dict(color="#e74c3c", width=3, dash="dash"),
                        name=f"Objective (Z={zo:.2f})",
                        hoverinfo="name"
                    ))
            elif abs(c1) > 1e-7:
                x_obj = zo / c1
                fig.add_trace(go.Scatter(
                    x=[x_obj, x_obj], y=[ymin, ymax],
                    mode="lines",
                    line=dict(color="#e74c3c", width=3, dash="dash"),
                    name=f"Objective (Z={zo:.2f})",
                    hoverinfo="name"
                ))

        # Check for multiple optimal corner points
        optimal_corners = []
        if optimal_obj is not None and corner_points and len(c) >= 2:
            c1, c2 = c[0], c[1]
            for pt in corner_points:
                if abs((c1 * pt[0] + c2 * pt[1]) - optimal_obj) < 1e-4:
                    optimal_corners.append(pt)

        # Highlight multiple optimal solution segment if exists
        if len(optimal_corners) >= 2:
            ox = [p[0] for p in optimal_corners]
            oy = [p[1] for p in optimal_corners]
            fig.add_trace(go.Scatter(
                x=ox, y=oy,
                mode="lines",
                line=dict(color="#d97706", width=5),
                name="Alternative Optima Segment",
                hoverinfo="name"
            ))

        fig.add_trace(go.Scatter(
            x=[xo], y=[yo],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#f39c12", line=dict(color="#d35400", width=2)),
            name="Optimal Solution",
            text=[f"Opt ({xo:.2f}, {yo:.2f})"],
            textposition="top right",
            hovertemplate=f"<b>Optimal Solution</b><br>{v1}: {xo:.4f}<br>{v2}: {yo:.4f}<br>Z*: {zo:.4f}<extra></extra>"
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, family="Arial")),
        xaxis=dict(title=v1, range=[xmin, xmax], zeroline=True, zerolinewidth=1.5, zerolinecolor="black"),
        yaxis=dict(title=v2, range=[ymin, ymax], zeroline=True, zerolinewidth=1.5, zerolinecolor="black"),
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40)
    )

    return fig
