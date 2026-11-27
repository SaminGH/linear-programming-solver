"""
Predefined educational LP problems for university Operations Research students.
"""

from typing import Any, Dict, List

EDUCATIONAL_EXAMPLES: List[Dict[str, Any]] = [
    {
        "id": "production_optimization",
        "title_en": "Example 1: Production Optimization (Standard 2D Max)",
        "title_fa": "مثال ۱: بهینه‌سازی تولید (حداکثرسازی استاندارد دوبعدی)",
        "description_en": "A factory produces two products X1 and X2 subject to three machine/labor constraints. Expected optimal solution: X1 = 40, X2 = 20, Z = 2200.",
        "description_fa": "یک کارخانه دو محصول X1 و X2 را با محدودیت‌های سه خط تولید می‌سازد. پاسخ بهینه مورد انتظار: X1 = 40، X2 = 20، Z = 2200.",
        "sense": "maximize",
        "c": [40.0, 30.0],
        "var_names": ["X1", "X2"],
        "bounds": [(0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Machine A", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
            {"name": "Machine B", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
            {"name": "Assembly", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 60.0},
        ],
        "expected_status": "OPTIMAL",
        "expected_objective": 2200.0,
    },
    {
        "id": "cost_minimization",
        "title_en": "Example 2: Cost Minimization (2D Min with >=)",
        "title_fa": "مثال ۲: کمینه‌سازی هزینه (حداقل‌سازی دوبعدی با نامساوی‌های >=)",
        "description_en": "Minimize total costs satisfying minimum nutritional or production requirements. Expected optimal solution at X1 = 20, X2 = 0 with Z = 100.",
        "description_fa": "کمینه‌سازی هزینه کل با برآورده ساختن حداقل الزامات تعیین شده. نقطه بهینه در X1 = 20 و X2 = 0 با هزینه Z = 100 به دست می‌آید.",
        "sense": "minimize",
        "c": [5.0, 8.0],
        "var_names": ["X1", "X2"],
        "bounds": [(0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Requirement 1", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 20.0},
            {"name": "Requirement 2", "coeffs": [2.0, 1.0], "sign": ">=", "rhs": 30.0},
        ],
        "expected_status": "OPTIMAL",
        "expected_objective": 100.0,
    },
    {
        "id": "infeasible_problem",
        "title_en": "Example 3: Infeasible Problem (Contradictory Constraints)",
        "title_fa": "مثال ۳: مسئله بدون جواب موجه (محدودیت‌های متناقض)",
        "description_en": "Constraints cannot be satisfied simultaneously (X1 + X2 <= 5 and X1 + X2 >= 10). Feasible region is empty.",
        "description_fa": "محدودیت‌ها تناقض دارند و همزمان ارضا نمی‌شوند (X1 + X2 <= 5 و X1 + X2 >= 10). ناحیه موجه تهی است.",
        "sense": "maximize",
        "c": [1.0, 1.0],
        "var_names": ["X1", "X2"],
        "bounds": [(0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Upper Limit", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 5.0},
            {"name": "Lower Demand", "coeffs": [1.0, 1.0], "sign": ">=", "rhs": 10.0},
        ],
        "expected_status": "INFEASIBLE",
        "expected_objective": None,
    },
    {
        "id": "unbounded_problem",
        "title_en": "Example 4: Unbounded Problem (Infinite Improvement)",
        "title_fa": "مثال ۴: مسئله نامحدود (بهبود نامتناهی تابع هدف)",
        "description_en": "The objective function can increase indefinitely in the feasible region without bound.",
        "description_fa": "مقدار تابع هدف می‌تواند درون ناحیه موجه بدون کران بالا افزایش یابد و به سمت مثبت بی‌نهایت میل کند.",
        "sense": "maximize",
        "c": [1.0, 1.0],
        "var_names": ["X1", "X2"],
        "bounds": [(0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Relative Limit", "coeffs": [1.0, -1.0], "sign": "<=", "rhs": 5.0},
        ],
        "expected_status": "UNBOUNDED",
        "expected_objective": None,
    },
    {
        "id": "three_variable_blending",
        "title_en": "Example 5: Three-Variable Blending Problem",
        "title_fa": "مثال ۵: مسئله ترکیب سه متغیره (تغذیه / آلیاژ)",
        "description_en": "Minimizing material cost with three components X1, X2, X3 under nutritional constraints and capacity.",
        "description_fa": "کمینه‌سازی هزینه مواد با سه مؤلفه X1، X2 و X3 با رعایت حداقل پروتئین و ویتامین و ظرفیت کل.",
        "sense": "minimize",
        "c": [3.0, 2.0, 4.0],
        "var_names": ["X1", "X2", "X3"],
        "bounds": [(0.0, None), (0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Protein", "coeffs": [2.0, 1.0, 3.0], "sign": ">=", "rhs": 30.0},
            {"name": "Vitamin", "coeffs": [1.0, 2.0, 1.0], "sign": ">=", "rhs": 24.0},
            {"name": "Max Capacity", "coeffs": [1.0, 1.0, 1.0], "sign": "<=", "rhs": 40.0},
        ],
        "expected_status": "OPTIMAL",
        "expected_objective": 52.0,
    },
    {
        "id": "multiple_optimal",
        "title_en": "Example 6: Multiple Optimal Solutions (Alternative Optima)",
        "title_fa": "مثال ۶: چند جواب بهینه (جواب‌های بهینه آلترناتیو)",
        "description_en": "Objective line is parallel to the binding constraint line X1 + 2*X2 = 10, producing an infinite segment of optimal solutions.",
        "description_fa": "شیب خط تابع هدف موازی با خط محدودیت اکتیو X1 + 2*X2 = 10 است، در نتیجه کل پاره‌خط مرزی جواب بهینه است.",
        "sense": "maximize",
        "c": [2.0, 4.0],
        "var_names": ["X1", "X2"],
        "bounds": [(0.0, None), (0.0, None)],
        "constraints": [
            {"name": "Shared Slope", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 10.0},
            {"name": "Cap X1", "coeffs": [1.0, 0.0], "sign": "<=", "rhs": 4.0},
        ],
        "expected_status": "OPTIMAL",
        "expected_objective": 20.0,
    }
]


def get_example_by_id(example_id: str) -> Dict[str, Any]:
    """Retrieve example dictionary by ID."""
    for ex in EDUCATIONAL_EXAMPLES:
        if ex["id"] == example_id:
            return ex
    raise KeyError(f"Example with ID '{example_id}' not found.")
