"""
Mathematical optimization engine using SciPy's HiGHS solver.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linprog, OptimizeResult

from validation import validate_lp_inputs, ValidationError


@dataclass
class ConstraintEvaluation:
    name: str
    expression_str: str
    lhs_value: float
    sign: str
    rhs_value: float
    slack_or_surplus: float
    is_active: bool
    slack_type: str  # "Slack (<=)", "Surplus (>=)", "Residual (=)"
    shadow_price: Optional[float] = None


@dataclass
class SolverResult:
    success: bool
    status_code: int
    status_label: str  # "OPTIMAL", "INFEASIBLE", "UNBOUNDED", "ERROR"
    message: str
    optimization_type: str  # "maximize" or "minimize"
    objective_value: Optional[float] = None
    variable_values: Dict[str, float] = field(default_factory=dict)
    variable_array: List[float] = field(default_factory=list)
    constraint_evaluations: List[ConstraintEvaluation] = field(default_factory=list)
    active_constraints: List[str] = field(default_factory=list)
    reduced_costs: Dict[str, Optional[float]] = field(default_factory=dict)
    shadow_prices: Dict[str, Optional[float]] = field(default_factory=dict)
    raw_result: Optional[OptimizeResult] = None


def solve_lp(
    sense: str,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
    var_names: Optional[List[str]] = None,
    tolerance: float = 1e-6
) -> SolverResult:
    """
    Solve a linear programming problem using SciPy's linprog with HiGHS solver.
    
    Supports:
    - Maximize and Minimize
    - Arbitrary number of variables and constraints
    - <=, >=, and = constraints
    - Custom, nonnegative, nonpositive, and unrestricted variable bounds
    """
    # 1. Validate inputs
    is_valid, errors, clean_data = validate_lp_inputs(sense, c, constraints, bounds, var_names)
    if not is_valid:
        return SolverResult(
            success=False,
            status_code=-1,
            status_label="ERROR",
            message="; ".join(errors),
            optimization_type=sense,
        )

    opt_sense = clean_data["sense"]
    orig_c = np.array(clean_data["c"], dtype=float)
    num_vars = clean_data["num_vars"]
    names = clean_data["var_names"]
    clean_bounds = clean_data["bounds"]
    clean_constraints = clean_data["constraints"]

    # 2. Objective conversion: SciPy minimizes by default
    if opt_sense == "maximize":
        c_solver = -orig_c
    else:
        c_solver = orig_c.copy()

    # 3. Constraint matrices assembly
    # We maintain mapping from original constraint index to row in A_ub or A_eq
    A_ub_rows: List[List[float]] = []
    b_ub_vals: List[float] = []
    A_eq_rows: List[List[float]] = []
    b_eq_vals: List[float] = []

    # Map original index -> ("ub" or "eq", row_index, multiplier)
    constraint_mapping: List[Tuple[str, int, float]] = []

    for con in clean_constraints:
        coeffs = con["coeffs"]
        sign = con["sign"]
        rhs = con["rhs"]

        if sign == "<=":
            idx = len(A_ub_rows)
            A_ub_rows.append(coeffs)
            b_ub_vals.append(rhs)
            constraint_mapping.append(("ub", idx, 1.0))
        elif sign == ">=":
            # Convert a^T x >= b to -a^T x <= -b
            idx = len(A_ub_rows)
            A_ub_rows.append([-val for val in coeffs])
            b_ub_vals.append(-rhs)
            constraint_mapping.append(("ub", idx, -1.0))
        elif sign == "=":
            idx = len(A_eq_rows)
            A_eq_rows.append(coeffs)
            b_eq_vals.append(rhs)
            constraint_mapping.append(("eq", idx, 1.0))

    A_ub = np.array(A_ub_rows, dtype=float) if A_ub_rows else None
    b_ub = np.array(b_ub_vals, dtype=float) if b_ub_vals else None
    A_eq = np.array(A_eq_rows, dtype=float) if A_eq_rows else None
    b_eq = np.array(b_eq_vals, dtype=float) if b_eq_vals else None

    # 4. Invoke SciPy linprog with method="highs"
    try:
        res = linprog(
            c=c_solver,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=clean_bounds,
            method="highs"
        )
    except Exception as e:
        return SolverResult(
            success=False,
            status_code=-2,
            status_label="ERROR",
            message=f"Solver execution failed: {str(e)}",
            optimization_type=opt_sense,
        )

    # 5. Process status codes
    # HiGHS status: 0 = Optimal, 1 = Iteration limit, 2 = Infeasible, 3 = Unbounded, 4 = Numerical difficulties
    if res.status == 0:
        status_label = "OPTIMAL"
        user_msg = "Optimal solution found."
        is_success = True
    elif res.status == 2:
        status_label = "INFEASIBLE"
        user_msg = "The problem has no feasible solution. The constraints are contradictory or cannot be satisfied simultaneously."
        is_success = False
    elif res.status == 3:
        status_label = "UNBOUNDED"
        user_msg = "The objective function is unbounded. The objective value can improve without bound under the defined constraints."
        is_success = False
    else:
        status_label = "ERROR"
        user_msg = f"Solver returned non-optimal status: {res.message}"
        is_success = False

    # If not optimal, return early with appropriate status
    if not is_success or res.x is None:
        return SolverResult(
            success=False,
            status_code=int(res.status),
            status_label=status_label,
            message=user_msg,
            optimization_type=opt_sense,
            raw_result=res,
        )

    # 6. Calculate decision variables and true objective value
    x_opt = np.array(res.x, dtype=float)
    # Numerical clean-up: snap near-zero to 0.0
    x_opt = np.where(np.abs(x_opt) < tolerance, 0.0, x_opt)

    var_dict = {names[i]: float(x_opt[i]) for i in range(num_vars)}
    # Direct computation of true objective value Z = c^T x
    true_obj_val = float(np.dot(orig_c, x_opt))

    # 7. Extract dual marginals from HiGHS
    # HiGHS returns marginals: res.ineqlin.marginals, res.eqlin.marginals, res.lower.marginals, res.upper.marginals
    dual_ub = None
    dual_eq = None
    rc_vars = None

    if hasattr(res, "ineqlin") and res.ineqlin is not None and hasattr(res.ineqlin, "marginals"):
        dual_ub = res.ineqlin.marginals
    if hasattr(res, "eqlin") and res.eqlin is not None and hasattr(res.eqlin, "marginals"):
        dual_eq = res.eqlin.marginals
    
    # Reduced costs on variables
    # In HiGHS, variable marginals are lower and upper marginals
    var_reduced_costs: Dict[str, Optional[float]] = {}
    if hasattr(res, "lower") and hasattr(res, "upper") and res.lower is not None and res.upper is not None:
        try:
            low_m = np.array(res.lower.marginals) if hasattr(res.lower, "marginals") else np.zeros(num_vars)
            upp_m = np.array(res.upper.marginals) if hasattr(res.upper, "marginals") else np.zeros(num_vars)
            net_rc = low_m + upp_m
            for i, name in enumerate(names):
                val = float(net_rc[i])
                var_reduced_costs[name] = 0.0 if abs(val) < tolerance else val
        except Exception:
            for name in names:
                var_reduced_costs[name] = None
    else:
        for name in names:
            var_reduced_costs[name] = None

    # 8. Constraint evaluation and Slack/Surplus calculation
    evaluations: List[ConstraintEvaluation] = []
    active_names: List[str] = []
    shadow_prices_dict: Dict[str, Optional[float]] = {}

    for i, con in enumerate(clean_constraints):
        c_coeffs = np.array(con["coeffs"], dtype=float)
        c_sign = con["sign"]
        c_rhs = float(con["rhs"])
        c_name = con.get("name", f"C{i+1}")

        lhs_val = float(np.dot(c_coeffs, x_opt))
        
        # Slack / Surplus / Residual
        if c_sign == "<=":
            slack_val = c_rhs - lhs_val
            slack_type = "Slack (<=)"
            is_active = abs(slack_val) <= tolerance
        elif c_sign == ">=":
            slack_val = lhs_val - c_rhs
            slack_type = "Surplus (>=)"
            is_active = abs(slack_val) <= tolerance
        else:  # "="
            slack_val = abs(lhs_val - c_rhs)
            slack_type = "Residual (=)"
            is_active = slack_val <= tolerance

        if is_active:
            active_names.append(c_name)

        # Shadow price calculation from HiGHS duals
        mapping_type, row_idx, mult = constraint_mapping[i]
        c_shadow: Optional[float] = None
        
        try:
            if mapping_type == "ub" and dual_ub is not None and len(dual_ub) > row_idx:
                raw_dual = float(dual_ub[row_idx])
                # For minimization, dZ/db_ub = raw_dual
                # For maximization, dZ/db_ub = -raw_dual
                # Since >= constraints were multiplied by -1:
                if opt_sense == "maximize":
                    c_shadow = -raw_dual * mult
                else:
                    c_shadow = raw_dual * mult
            elif mapping_type == "eq" and dual_eq is not None and len(dual_eq) > row_idx:
                raw_dual = float(dual_eq[row_idx])
                if opt_sense == "maximize":
                    c_shadow = -raw_dual
                else:
                    c_shadow = raw_dual
        except Exception:
            c_shadow = None

        if c_shadow is not None and abs(c_shadow) < tolerance:
            c_shadow = 0.0

        shadow_prices_dict[c_name] = c_shadow

        # Form string representation
        terms = []
        for v_idx, cf in enumerate(c_coeffs):
            if cf == 0:
                continue
            v_name = names[v_idx]
            cf_str = f"{cf:g}"
            if cf == 1:
                terms.append(f"{v_name}")
            elif cf == -1:
                terms.append(f"-{v_name}")
            else:
                terms.append(f"{cf_str}{v_name}")
        expr_str = " + ".join(terms).replace("+ -", "- ") if terms else "0"

        evaluations.append(ConstraintEvaluation(
            name=c_name,
            expression_str=f"{expr_str} {c_sign} {c_rhs:g}",
            lhs_value=lhs_val,
            sign=c_sign,
            rhs_value=c_rhs,
            slack_or_surplus=float(slack_val),
            is_active=is_active,
            slack_type=slack_type,
            shadow_price=c_shadow
        ))

    return SolverResult(
        success=True,
        status_code=int(res.status),
        status_label="OPTIMAL",
        message=user_msg,
        optimization_type=opt_sense,
        objective_value=true_obj_val,
        variable_values=var_dict,
        variable_array=x_opt.tolist(),
        constraint_evaluations=evaluations,
        active_constraints=active_names,
        reduced_costs=var_reduced_costs,
        shadow_prices=shadow_prices_dict,
        raw_result=res,
    )
