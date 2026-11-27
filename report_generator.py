"""
Report generation module for Linear Programming Solver.
Generates comprehensive PDF reports using ReportLab and structured CSV exports.
"""

import io
import csv
from datetime import datetime
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

from solver import SolverResult
from visualization import create_matplotlib_plot


def generate_csv_report(
    result: SolverResult,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[tuple],
    var_names: List[str]
) -> str:
    """Generate a clean CSV summary string of problem and solution."""
    output = io.StringIO()
    writer = csv.writer(output)

    # 1. Summary
    writer.writerow(["LINEAR PROGRAMMING OPTIMIZATION REPORT"])
    writer.writerow(["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow(["Optimization Type", result.optimization_type.upper()])
    writer.writerow(["Solver Status", result.status_label])
    writer.writerow(["Optimal Objective Value", f"{result.objective_value:.6f}" if result.objective_value is not None else "N/A"])
    writer.writerow([])

    # 2. Variables
    writer.writerow(["DECISION VARIABLES"])
    writer.writerow(["Variable", "Optimal Value", "Lower Bound", "Upper Bound", "Reduced Cost"])
    for i, name in enumerate(var_names):
        val = result.variable_values.get(name, 0.0) if result.success else "N/A"
        lb, ub = bounds[i] if i < len(bounds) else (0.0, None)
        rc = result.reduced_costs.get(name) if result.success else None
        rc_str = f"{rc:.4f}" if rc is not None else "N/A"
        val_str = f"{val:.6f}" if isinstance(val, (int, float)) else str(val)
        writer.writerow([name, val_str, str(lb), str(ub), rc_str])
    writer.writerow([])

    # 3. Constraints
    writer.writerow(["CONSTRAINTS EVALUATION"])
    writer.writerow(["Constraint", "Expression", "LHS", "Sign", "RHS", "Slack/Surplus", "Active", "Shadow Price"])
    for ev in result.constraint_evaluations:
        sp_str = f"{ev.shadow_price:.4f}" if ev.shadow_price is not None else "N/A"
        writer.writerow([
            ev.name,
            ev.expression_str,
            f"{ev.lhs_value:.4f}",
            ev.sign,
            f"{ev.rhs_value:.4f}",
            f"{ev.slack_or_surplus:.4f}",
            "YES" if ev.is_active else "NO",
            sp_str
        ])

    return output.getvalue()


def generate_pdf_report(
    result: SolverResult,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[tuple],
    var_names: List[str],
    language: str = "en"
) -> bytes:
    """
    Generate an official, publication-quality PDF report using ReportLab.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=15
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11
    )
    header_cell_style = ParagraphStyle(
        "HeaderCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.white
    )

    elements = []

    # Title Banner
    elements.append(Paragraph("Linear Programming Optimization Report", title_style))
    date_str = datetime.now().strftime("%B %d, %Y - %H:%M:%S")
    elements.append(Paragraph(f"LP Solver Professional Suite | Generated: {date_str}", subtitle_style))
    elements.append(Spacer(1, 10))

    # Problem Overview Box
    sense_str = result.optimization_type.upper()
    obj_terms = []
    for i, cf in enumerate(c):
        v = var_names[i]
        if cf == 1:
            obj_terms.append(f"{v}")
        elif cf == -1:
            obj_terms.append(f"-{v}")
        else:
            obj_terms.append(f"{cf:g}{v}")
    obj_str = " + ".join(obj_terms).replace("+ -", "- ")

    status_color = "#16a34a" if result.status_label == "OPTIMAL" else ("#dc2626" if result.status_label == "INFEASIBLE" else "#d97706")
    
    summary_data = [
        [
            Paragraph("<b>Optimization Type:</b>", cell_style),
            Paragraph(sense_str, cell_style),
            Paragraph("<b>Status:</b>", cell_style),
            Paragraph(f"<font color='{status_color}'><b>{result.status_label}</b></font>", cell_style),
        ],
        [
            Paragraph("<b>Objective Function:</b>", cell_style),
            Paragraph(f"{sense_str} Z = {obj_str}", cell_style),
            Paragraph("<b>Optimal Z*:</b>", cell_style),
            Paragraph(f"<b>{result.objective_value:.4f}</b>" if result.objective_value is not None else "None", cell_style),
        ]
    ]
    summary_table = Table(summary_data, colWidths=[110, 160, 90, 160])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 12))

    # Non-optimal warning if applicable
    if not result.success:
        err_data = [[
            Paragraph(f"<b>Notice:</b> {result.message}", cell_style)
        ]]
        err_table = Table(err_data, colWidths=[520])
        err_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#ef4444")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        elements.append(err_table)
        elements.append(Spacer(1, 12))

    # Decision Variables Table
    elements.append(Paragraph("1. Decision Variables", h2_style))
    var_table_rows = [[
        Paragraph("Variable", header_cell_style),
        Paragraph("Optimal Value", header_cell_style),
        Paragraph("Bounds", header_cell_style),
        Paragraph("Reduced Cost", header_cell_style),
    ]]

    for i, name in enumerate(var_names):
        val = result.variable_values.get(name, 0.0) if result.success else "N/A"
        val_str = f"{val:.4f}" if isinstance(val, (int, float)) else str(val)
        lb, ub = bounds[i] if i < len(bounds) else (0.0, None)
        lb_str = "-inf" if lb is None else f"{lb:g}"
        ub_str = "+inf" if ub is None else f"{ub:g}"
        b_str = f"[{lb_str}, {ub_str}]"
        rc = result.reduced_costs.get(name) if result.success else None
        rc_str = f"{rc:.4f}" if rc is not None else "-"

        var_table_rows.append([
            Paragraph(name, cell_style),
            Paragraph(val_str, cell_style),
            Paragraph(b_str, cell_style),
            Paragraph(rc_str, cell_style),
        ])

    var_table = Table(var_table_rows, colWidths=[100, 140, 140, 140])
    var_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(var_table)
    elements.append(Spacer(1, 14))

    # Constraints Evaluation Table
    if result.constraint_evaluations:
        elements.append(Paragraph("2. Constraint Evaluation & Slack Analysis", h2_style))
        con_table_rows = [[
            Paragraph("Constraint", header_cell_style),
            Paragraph("Formula", header_cell_style),
            Paragraph("LHS", header_cell_style),
            Paragraph("Sign", header_cell_style),
            Paragraph("RHS", header_cell_style),
            Paragraph("Slack", header_cell_style),
            Paragraph("Status", header_cell_style),
            Paragraph("Shadow Price", header_cell_style),
        ]]

        for ev in result.constraint_evaluations:
            status_text = "<b>ACTIVE</b>" if ev.is_active else "Inactive"
            sp_val = f"{ev.shadow_price:.4f}" if ev.shadow_price is not None else "-"
            con_table_rows.append([
                Paragraph(ev.name, cell_style),
                Paragraph(ev.expression_str, cell_style),
                Paragraph(f"{ev.lhs_value:.3f}", cell_style),
                Paragraph(ev.sign, cell_style),
                Paragraph(f"{ev.rhs_value:.3f}", cell_style),
                Paragraph(f"{ev.slack_or_surplus:.3f}", cell_style),
                Paragraph(status_text, cell_style),
                Paragraph(sp_val, cell_style),
            ])

        con_table = Table(con_table_rows, colWidths=[65, 120, 50, 30, 50, 55, 65, 85])
        con_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(con_table)
        elements.append(Spacer(1, 14))

    # If 2-variable problem, render and embed graphical plot image
    if len(var_names) == 2 and result.success:
        try:
            x_opt_tuple = (result.variable_values[var_names[0]], result.variable_values[var_names[1]])
            fig = create_matplotlib_plot(
                sense=result.optimization_type,
                c=c,
                constraints=constraints,
                bounds=bounds,
                optimal_point=x_opt_tuple,
                optimal_obj=result.objective_value,
                var_names=var_names,
                title="Feasible Region & Optimal Solution"
            )
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=160, bbox_inches="tight")
            plt.close(fig)
            img_buf.seek(0)

            elements.append(KeepTogether([
                Paragraph("3. Graphical Optimization Analysis", h2_style),
                Spacer(1, 4),
                Image(img_buf, width=460, height=340)
            ]))
        except Exception:
            pass

    doc.build(elements)
    return buffer.getvalue()
