"""
Bilingual (English and Persian) translations and localization dictionary.
"""

from typing import Any, Dict

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "app_title": {
        "en": "Linear Programming Solver",
        "fa": "سامانه حل برنامه‌ریزی خطی (LP Solver)",
    },
    "app_subtitle": {
        "en": "Operations Research Optimization & Sensitivity Analysis Studio",
        "fa": "استودیوی بهینه‌سازی و تحلیل حساسیت تحقیق در عملیات",
    },
    "nav_definition": {
        "en": "Problem Definition",
        "fa": "تعریف مسئله",
    },
    "nav_results": {
        "en": "Results & Analysis",
        "fa": "نتایج و تحلیل بهینگی",
    },
    "nav_graphical": {
        "en": "Graphical Analysis",
        "fa": "تحلیل نموداری (دوبعدی)",
    },
    "nav_sensitivity": {
        "en": "Sensitivity Analysis",
        "fa": "تحلیل حساسیت",
    },
    "nav_examples": {
        "en": "Educational Examples",
        "fa": "مسائل آموزشی آماده",
    },
    "nav_about": {
        "en": "About Project",
        "fa": "درباره پروژه",
    },
    "opt_type": {
        "en": "Optimization Type",
        "fa": "نوع بهینه‌سازی",
    },
    "maximize": {
        "en": "Maximize",
        "fa": "حداکثرسازی (Max)",
    },
    "minimize": {
        "en": "Minimize",
        "fa": "حداقل‌سازی (Min)",
    },
    "num_vars": {
        "en": "Number of Decision Variables",
        "fa": "تعداد متغیرهای تصمیم",
    },
    "num_constraints": {
        "en": "Number of Constraints",
        "fa": "تعداد محدودیت‌ها",
    },
    "obj_function": {
        "en": "Objective Function Coefficients",
        "fa": "ضرایب تابع هدف",
    },
    "constraints_section": {
        "en": "Constraints Definition",
        "fa": "تعریف محدودیت‌ها",
    },
    "var_bounds_section": {
        "en": "Variable Bounds & Restrictions",
        "fa": "کران‌ها و دامنه متغیرها",
    },
    "bound_nonnegative": {
        "en": "Nonnegative (Xi >= 0)",
        "fa": "غیرمنفی (Xi >= 0)",
    },
    "bound_nonpositive": {
        "en": "Nonpositive (Xi <= 0)",
        "fa": "غیرمثبت (Xi <= 0)",
    },
    "bound_unrestricted": {
        "en": "Unrestricted / Free in Sign",
        "fa": "آزاد در علامت (Free)",
    },
    "bound_custom": {
        "en": "Custom Bounds [Lower, Upper]",
        "fa": "کران دلخواه [پایین, بالا]",
    },
    "solve_button": {
        "en": "Solve LP Problem",
        "fa": "حل مسئله برنامه‌ریزی خطی",
    },
    "math_formulation": {
        "en": "Mathematical Formulation Preview",
        "fa": "پیش‌نمایش فرمول‌بندی ریاضی",
    },
    "status_optimal": {
        "en": "Optimal Solution Found",
        "fa": "جواب بهینه با موفقیت یافت شد",
    },
    "status_infeasible": {
        "en": "Infeasible Problem (No Feasible Solution)",
        "fa": "مسئله ناموجه (بدون جواب ممکن)",
    },
    "status_unbounded": {
        "en": "Unbounded Problem (Infinite Improvement)",
        "fa": "مسئله نامحدود (بهبود بدون کران تابع هدف)",
    },
    "opt_value": {
        "en": "Optimal Objective Value (Z*)",
        "fa": "مقدار بهینه تابع هدف (Z*)",
    },
    "var_table_title": {
        "en": "Decision Variables Summary",
        "fa": "جدول مقادیر متغیرهای تصمیم",
    },
    "col_variable": {
        "en": "Variable",
        "fa": "متغیر",
    },
    "col_value": {
        "en": "Optimal Value",
        "fa": "مقدار بهینه",
    },
    "col_reduced_cost": {
        "en": "Reduced Cost",
        "fa": "قیمت کاهش‌یافته",
    },
    "col_bounds": {
        "en": "Bounds",
        "fa": "کران‌ها",
    },
    "constraint_table_title": {
        "en": "Constraint Evaluation & Slack Analysis",
        "fa": "تحلیل محدودیت‌ها و متغیرهای کمکی / مازاد",
    },
    "col_constraint": {
        "en": "Constraint",
        "fa": "محدودیت",
    },
    "col_lhs": {
        "en": "Calculated LHS",
        "fa": "مقدار سمت چپ (LHS)",
    },
    "col_sign": {
        "en": "Sign",
        "fa": "علامت",
    },
    "col_rhs": {
        "en": "RHS",
        "fa": "سمت راست (RHS)",
    },
    "col_slack": {
        "en": "Slack / Surplus / Residual",
        "fa": "مقدار کمکی / مازاد",
    },
    "col_status": {
        "en": "Binding Status",
        "fa": "وضعیت اکتیو بودن",
    },
    "col_shadow_price": {
        "en": "Shadow Price (Dual)",
        "fa": "قیمت سایه (متغیر دوگان)",
    },
    "active": {
        "en": "Active (Binding)",
        "fa": "اکتیو (محدودکننده)",
    },
    "inactive": {
        "en": "Inactive (Non-binding)",
        "fa": "غیراکتیو (دارای کمکی)",
    },
    "satisfied": {
        "en": "Satisfied",
        "fa": "برقرار (تساوی)",
    },
    "export_pdf": {
        "en": "Download Official PDF Report",
        "fa": "دانلود گزارش رسمی PDF",
    },
    "export_csv": {
        "en": "Export Results to CSV",
        "fa": "خروجی نتایج به فرمت CSV",
    },
    "what_if_title": {
        "en": "Interactive 'What-If' Numerical Re-Optimization",
        "fa": "آزمایش فرضی و تحلیل مجدد عددی (What-If)",
    },
    "what_if_desc": {
        "en": "Modify a constraint's RHS value to observe how the actual solver recalculates the optimal solution and objective value.",
        "fa": "مقدار سمت راست (RHS) یک محدودیت را تغییر دهید تا نحوه محاسبه مجدد جواب توسط سالور واقعی و تغییرات تابع هدف را مشاهده کنید.",
    },
    "select_constraint": {
        "en": "Select Constraint to Perturb",
        "fa": "انتخاب محدودیت جهت تغییر",
    },
    "new_rhs_val": {
        "en": "New RHS Value",
        "fa": "مقدار جدید سمت راست (RHS)",
    },
    "run_reopt": {
        "en": "Re-solve with Modified Parameter",
        "fa": "حل مجدد با پارامتر تغییر یافته",
    },
    "higher_dim_note": {
        "en": "Note: 2D geometric visualization is only mathematically defined for 2-variable problems. Your problem currently has {n} variables. Please review the exact numerical solution in the Results tab.",
        "fa": "توجه: نمایش هندسی دو‌بعدی تنها برای مسائل با دقیقاً ۲ متغیر امکان‌پذیر است. مسئله شما در حال حاضر دارای {n} متغیر است. لطفاً نتایج دقیق را در برگه «نتایج و تحلیل» ملاحظه فرمایید.",
    },
    "corner_points_title": {
        "en": "Feasible Region Extreme (Corner) Points",
        "fa": "نقاط گوشه‌ای (رأس‌های) ناحیه موجه",
    },
}


def t(key: str, lang: str = "en", **kwargs) -> str:
    """Retrieve translated string with optional formatting."""
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    text = entry.get(lang, entry.get("en", key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def get_rtl_css(is_persian: bool) -> str:
    """Return custom CSS for modern UI and right-to-left layout when Persian is active."""
    if is_persian:
        return """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700&display=swap" rel="stylesheet">
        <style>
            html, body, [class*="css"], .stMarkdown, .stText, p, div, span, h1, h2, h3, h4, h5, h6, label {
                font-family: 'Vazirmatn', -apple-system, BlinkMacSystemFont, 'Segoe UI', Tahoma, Arial, sans-serif !important;
                direction: rtl !important;
                text-align: right !important;
            }
            .stMetric label {
                text-align: right !important;
            }
            .stDataFrame, table {
                direction: rtl !important;
            }
            .stSidebar {
                direction: rtl !important;
                text-align: right !important;
            }
            /* Keep math formulas and numbers LTR */
            .katex, .katex-display, code, pre {
                direction: ltr !important;
                text-align: left !important;
                display: inline-block;
            }
            .card-highlight {
                background: #f8fafc;
                border-radius: 10px;
                padding: 16px;
                border-right: 5px solid #2563eb;
                margin-bottom: 12px;
            }
        </style>
        """
    else:
        return """
        <style>
            html, body, [class*="css"], .stMarkdown, .stText, p, div, span, h1, h2, h3, h4, h5, h6, label {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;
                direction: ltr !important;
                text-align: left !important;
            }
            .card-highlight {
                background: #f8fafc;
                border-radius: 10px;
                padding: 16px;
                border-left: 5px solid #2563eb;
                margin-bottom: 12px;
            }
        </style>
        """
