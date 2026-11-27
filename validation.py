"""
Input validation and mathematical consistency checks for Linear Programming Solver.
"""

from typing import Any, Dict, List, Optional, Tuple
import math


class ValidationError(Exception):
    """Custom exception raised for invalid LP problem configurations."""
    pass


SUPPORTED_SIGNS = {"<=", ">=", "=", "≤", "≥"}
SENSE_MAX = {"maximize", "max"}
SENSE_MIN = {"minimize", "min"}


def normalize_sign(sign: str) -> str:
    """Normalize mathematical sign strings to '<=', '>=', or '='."""
    sign = str(sign).strip()
    if sign in ("<=", "≤", "=<"):
        return "<="
    elif sign in (">=", "≥", "=>"):
        return ">="
    elif sign in ("=", "=="):
        return "="
    raise ValueError(f"Unsupported constraint sign: '{sign}'. Supported signs: <=, >=, =")


def validate_number(value: Any, field_name: str) -> float:
    """Validate that a value can be converted to a finite float."""
    if value is None:
        raise ValidationError(f"Field '{field_name}' cannot be None.")
    try:
        val = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"Field '{field_name}' must be a valid number, got: {value}")
    
    if math.isnan(val) or math.isinf(val):
        raise ValidationError(f"Field '{field_name}' must be finite, got: {value}")
    return val


def validate_bounds(bounds: List[Tuple[Optional[float], Optional[float]]], num_vars: int) -> List[Tuple[Optional[float], Optional[float]]]:
    """Validate variable bounds list."""
    if len(bounds) != num_vars:
        raise ValidationError(f"Expected {num_vars} bounds, but got {len(bounds)}.")
    
    validated_bounds = []
    for idx, (lb, ub) in enumerate(bounds):
        v_lb = None if lb is None else validate_number(lb, f"x{idx+1} lower bound")
        v_ub = None if ub is None else validate_number(ub, f"x{idx+1} upper bound")
        
        if v_lb is not None and v_ub is not None:
            if v_lb > v_ub + 1e-12:
                raise ValidationError(
                    f"Variable X{idx+1}: Lower bound ({v_lb}) cannot be greater than upper bound ({v_ub})."
                )
        validated_bounds.append((v_lb, v_ub))
    return validated_bounds


def validate_lp_inputs(
    sense: str,
    c: List[Any],
    constraints: List[Dict[str, Any]],
    bounds: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
    var_names: Optional[List[str]] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validate all inputs for an LP problem.
    
    Returns:
        (is_valid, error_messages, clean_data_dict)
    """
    errors: List[str] = []
    
    # 1. Sense validation
    clean_sense = str(sense).strip().lower()
    if clean_sense in SENSE_MAX:
        clean_sense = "maximize"
    elif clean_sense in SENSE_MIN:
        clean_sense = "minimize"
    else:
        errors.append(f"Invalid optimization sense '{sense}'. Choose 'maximize' or 'minimize'.")

    # 2. Objective coefficients validation
    if not c or len(c) == 0:
        errors.append("Objective function coefficients cannot be empty.")
        num_vars = 0
        clean_c: List[float] = []
    else:
        num_vars = len(c)
        clean_c = []
        for i, val in enumerate(c):
            try:
                clean_c.append(validate_number(val, f"Objective coefficient c[{i+1}]"))
            except ValidationError as err:
                errors.append(str(err))

    # 3. Variable names
    if var_names is None or len(var_names) != num_vars:
        clean_var_names = [f"X{i+1}" for i in range(num_vars)]
    else:
        clean_var_names = [str(name).strip() or f"X{i+1}" for i, name in enumerate(var_names)]

    # 4. Bounds validation
    clean_bounds: List[Tuple[Optional[float], Optional[float]]] = []
    if bounds is None:
        clean_bounds = [(0.0, None) for _ in range(num_vars)]
    else:
        try:
            clean_bounds = validate_bounds(bounds, num_vars)
        except ValidationError as err:
            errors.append(str(err))

    # 5. Constraints validation
    clean_constraints: List[Dict[str, Any]] = []
    if constraints is not None:
        for c_idx, con in enumerate(constraints):
            prefix = f"Constraint {c_idx+1}"
            raw_coeffs = con.get("coeffs", [])
            raw_sign = con.get("sign", "<=")
            raw_rhs = con.get("rhs", 0.0)
            name = con.get("name", f"C{c_idx+1}")

            if len(raw_coeffs) != num_vars:
                errors.append(f"{prefix}: Expected {num_vars} coefficients, got {len(raw_coeffs)}.")
                continue

            clean_coeffs = []
            for v_idx, val in enumerate(raw_coeffs):
                try:
                    clean_coeffs.append(validate_number(val, f"{prefix} coefficient {clean_var_names[v_idx]}"))
                except ValidationError as err:
                    errors.append(str(err))

            try:
                norm_sign = normalize_sign(raw_sign)
            except ValueError as err:
                errors.append(f"{prefix}: {str(err)}")
                norm_sign = "<="

            try:
                clean_rhs = validate_number(raw_rhs, f"{prefix} RHS")
            except ValidationError as err:
                errors.append(str(err))
                clean_rhs = 0.0

            clean_constraints.append({
                "name": name,
                "coeffs": clean_coeffs,
                "sign": norm_sign,
                "rhs": clean_rhs
            })

    is_valid = len(errors) == 0
    clean_data = {
        "sense": clean_sense,
        "c": clean_c,
        "num_vars": num_vars,
        "var_names": clean_var_names,
        "bounds": clean_bounds,
        "constraints": clean_constraints,
    }
    return is_valid, errors, clean_data
