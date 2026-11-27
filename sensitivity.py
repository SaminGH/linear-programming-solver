"""
Sensitivity analysis module for Linear Programming.
Extracts solver marginals and provides numerical re-optimization tools.
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from solver import solve_lp, SolverResult


def interpret_shadow_price(
    shadow_price: Optional[float],
    sign: str,
    sense: str,
    constraint_name: str = "Constraint",
    language: str = "en"
) -> str:
    """Generate plain-language interpretation of a shadow price in English or Persian."""
    if shadow_price is None:
        return "اطلاعات متغیر دوگان در دسترس نیست." if language == "fa" else "Marginal value not available from solver."

    if abs(shadow_price) < 1e-6:
        if language == "fa":
            return f"محدودیت غیراکتیو (دارای متغیر کمکی/مازاد): تغییر کوچک در مقدار سمت راست (RHS) تاثیری بر تابع هدف بهینه ندارد."
        return f"Inactive constraint (has slack/surplus): A marginal change in RHS will not change the optimal objective value."

    sp = shadow_price
    is_max = sense.lower().startswith("max")

    if language == "fa":
        if is_max:
            if sign == "<=":
                return f"به ازای هر یک واحد افزایش در منبع سمت راست (RHS)، مقدار تابع هدف به میزان {sp:.4g} واحد افزایش خواهد یافت (در محدوده مجاز حساسیت)."
            elif sign == ">=":
                return f"به ازای هر یک واحد افزایش در حد پایین الزامی (RHS)، مقدار تابع هدف به میزان {abs(sp):.4g} واحد کاهش خواهد یافت."
            else:
                return f"تاثیر نهایی تغییر مقدار تساوی سمت راست (RHS) بر تابع هدف برابر با {sp:.4g} است."
        else:  # Minimize
            if sign == "<=":
                return f"به ازای هر یک واحد افزایش در سقف مجاز (RHS)، مقدار هزینه هدف به میزان {abs(sp):.4g} واحد کاهش (بهبود) می‌یابد."
            elif sign == ">=":
                return f"به ازای هر یک واحد افزایش در حداقل الزام (RHS)، مقدار هزینه تابع هدف به میزان {sp:.4g} واحد افزایش خواهد یافت."
            else:
                return f"تاثیر نهایی تغییر مقدار تساوی سمت راست (RHS) بر هزینه هدف برابر با {sp:.4g} است."
    else:
        if is_max:
            if sign == "<=":
                return f"Each 1-unit increase in available resource (RHS) increases the optimal objective value by {sp:.4g} (within the allowable range)."
            elif sign == ">=":
                return f"Each 1-unit increase in requirement (RHS) decreases the optimal objective value by {abs(sp):.4g}."
            else:
                return f"Marginal rate of change in objective value per 1-unit increase in RHS is {sp:.4g}."
        else:  # Minimize
            if sign == "<=":
                return f"Each 1-unit relaxation of the upper bound (RHS) decreases optimal cost by {abs(sp):.4g}."
            elif sign == ">=":
                return f"Each 1-unit increase in requirement (RHS) increases optimal cost by {sp:.4g}."
            else:
                return f"Marginal rate of change in optimal cost per 1-unit increase in RHS is {sp:.4g}."


def interpret_reduced_cost(
    var_name: str,
    val: float,
    reduced_cost: Optional[float],
    sense: str,
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    language: str = "en"
) -> str:
    """Interpret reduced cost for a decision variable."""
    if reduced_cost is None:
        return "قیمت کاهش‌یافته در دسترس نیست." if language == "fa" else "Reduced cost not available."

    is_max = sense.lower().startswith("max")
    rc = reduced_cost
    tol = 1e-5

    lb, ub = bounds if bounds is not None else (0.0, None)

    # Check if variable is non-basic at upper bound
    if ub is not None and abs(val - ub) <= tol:
        if language == "fa":
            return f"متغیر غیرپایه در سقف مجاز (کران بالا {ub:g}): قیمت کاهش‌یافته برابر {rc:.4g} است. افزایش کران بالا می‌تواند تابع هدف را بهبود دهد."
        return f"Non-basic at upper bound ({ub:g}): Marginal value is {rc:.4g}. Increasing the upper bound may improve the objective value."

    # Check if basic (strictly between bounds)
    is_strictly_between = (lb is None or val > lb + tol) and (ub is None or val < ub - tol)
    if is_strictly_between or (abs(val) > tol and abs(rc) <= tol):
        if language == "fa":
            return f"متغیر پایه (مقدار {val:.4g}): مقدار قیمت کاهش‌یافته صفر است زیرا متغیر در پایه بهینه حضور دارد."
        return f"Basic variable (value {val:.4g}): Reduced cost is zero because the variable is positive in the optimal basis."
    else:
        # Non-basic at lower bound or zero
        if language == "fa":
            if abs(rc) <= tol:
                return f"متغیر در کران (مقدار {val:.4g}) با هزینه کاهش‌یافته صفر: نشانه وجود جواب‌های بهینه چندگانه (آلترناتیو) در این جهت است."
            action = "افزایش" if is_max else "کاهش"
            return f"متغیر غیرپایه (مقدار {val:.4g}): ضریب تابع هدف این متغیر باید حداقل {abs(rc):.4g} واحد {action} یابد تا ورود آن به جواب بهینه سودمند شود."
        if abs(rc) <= tol:
            return f"Variable at bound (value {val:.4g}) with zero reduced cost: Indicates potential alternative optimal solutions along this edge."
        action = "increase" if is_max else "decrease"
        return f"Non-basic variable (value {val:.4g}): The objective coefficient must {action} by at least {abs(rc):.4g} for this variable to enter the optimal basis."


def reoptimize_rhs(
    sense: str,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    constraint_index: int,
    new_rhs: float,
    var_names: Optional[List[str]] = None,
    base_res: Optional[SolverResult] = None
) -> Dict[str, Any]:
    """
    Perform numerical re-optimization by changing the RHS of a specific constraint.
    Reuses base_res if provided to avoid redundant solves.
    """
    if not (0 <= constraint_index < len(constraints)):
        raise IndexError(f"Constraint index {constraint_index} out of range.")

    # Baseline solve only if not passed
    if base_res is None:
        base_res = solve_lp(sense, c, constraints, bounds, var_names)

    # Modified constraints (fast shallow dict copy instead of slow deepcopy)
    orig_rhs = constraints[constraint_index]["rhs"]
    mod_constraints = [dict(con) for con in constraints]
    mod_constraints[constraint_index] = dict(constraints[constraint_index])
    mod_constraints[constraint_index]["rhs"] = float(new_rhs)

    new_res = solve_lp(sense, c, mod_constraints, bounds, var_names)

    delta_rhs = float(new_rhs) - float(orig_rhs)
    
    con_name = mod_constraints[constraint_index].get("name", f"C{constraint_index+1}")
    con_sign = mod_constraints[constraint_index]["sign"]
    
    shadow_price = base_res.shadow_prices.get(con_name) if base_res.success else None

    old_obj = base_res.objective_value
    new_obj = new_res.objective_value

    delta_obj = (new_obj - old_obj) if (old_obj is not None and new_obj is not None) else None
    predicted_delta = (shadow_price * delta_rhs) if (shadow_price is not None) else None

    linearity_holds = False
    if delta_obj is not None and predicted_delta is not None:
        linearity_holds = abs(delta_obj - predicted_delta) < 1e-4

    return {
        "constraint_name": con_name,
        "constraint_sign": con_sign,
        "orig_rhs": orig_rhs,
        "new_rhs": new_rhs,
        "delta_rhs": delta_rhs,
        "base_success": base_res.success,
        "base_status": base_res.status_label,
        "base_objective": old_obj,
        "base_vars": base_res.variable_values,
        "new_success": new_res.success,
        "new_status": new_res.status_label,
        "new_objective": new_obj,
        "new_vars": new_res.variable_values,
        "delta_objective": delta_obj,
        "shadow_price": shadow_price,
        "predicted_delta": predicted_delta,
        "linearity_holds": linearity_holds,
    }


def compute_rhs_sensitivity_curve(
    sense: str,
    c: List[float],
    constraints: List[Dict[str, Any]],
    bounds: List[Tuple[Optional[float], Optional[float]]],
    constraint_index: int,
    delta_range: float = 20.0,
    steps: int = 21,
    var_names: Optional[List[str]] = None,
    base_res: Optional[SolverResult] = None
) -> Dict[str, Any]:
    """
    Sweep RHS value over [RHS - delta_range, RHS + delta_range] and re-solve at each point
    to build the empirical sensitivity curve.
    Reuses base_res so the baseline problem is only solved once.
    """
    if not (0 <= constraint_index < len(constraints)):
        raise IndexError("Invalid constraint index.")

    if base_res is None:
        base_res = solve_lp(sense, c, constraints, bounds, var_names)

    orig_rhs = constraints[constraint_index]["rhs"]
    rhs_values = np.linspace(orig_rhs - delta_range, orig_rhs + delta_range, steps)

    curve_rhs: List[float] = []
    curve_obj: List[Optional[float]] = []
    curve_status: List[str] = []

    for r_val in rhs_values:
        res = reoptimize_rhs(
            sense, c, constraints, bounds,
            constraint_index=constraint_index,
            new_rhs=float(r_val),
            var_names=var_names,
            base_res=base_res
        )
        curve_rhs.append(float(r_val))
        curve_obj.append(res["new_objective"] if res["new_success"] else None)
        curve_status.append(res["new_status"])

    return {
        "constraint_name": constraints[constraint_index].get("name", f"C{constraint_index+1}"),
        "orig_rhs": orig_rhs,
        "rhs_values": curve_rhs,
        "obj_values": curve_obj,
        "statuses": curve_status,
    }
