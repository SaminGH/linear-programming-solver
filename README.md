# Linear Programming Solver (LP Solver)
### Professional Operations Research & Mathematical Optimization Suite
**سامانه جامع حل و تحلیل مدل‌های برنامه‌ریزی خطی (تحقیق در عملیات)**

---

## 📌 1. Project Overview

**Linear Programming Solver (LP Solver)** is an institutional-grade, user-friendly interactive software application designed for modeling, solving, and conducting sensitivity analysis on **Linear Programming (LP)** problems.

Built using **Python 3.11+**, **Streamlit**, and **SciPy** (powered by the state-of-the-art **HiGHS** simplex and interior-point solver), the application provides students, researchers, and operations research practitioners with a comprehensive graphical environment without requiring manual programming.

---

## ✨ 2. Key Features

- **Dynamic Problem Formulation:**
  - Configurable decision variables (2 to 20 variables).
  - Arbitrary number of linear constraints.
  - All standard constraint signs supported: `<=`, `>=`, and `=`.
  - Flexible variable bounds: Nonnegative ($X_i \ge 0$), Nonpositive ($X_i \le 0$), Unrestricted / Free ($-\infty \le X_i \le +\infty$), and Custom intervals $[L_i, U_i]$.
  - Real-time LaTeX mathematical formula preview.

- **Reliable Mathematical Engine (SciPy HiGHS):**
  - Maximization and Minimization problems handled rigorously.
  - Exact objective value calculation ($Z^* = \sum c_j X_j^*$).
  - Full optimization status detection: **Optimal**, **Infeasible**, and **Unbounded**.
  - Constraint evaluation: Left-Hand Side (LHS), Right-Hand Side (RHS), Slack ($<=$), Surplus ($>=$), and Residual ($=$) with Active/Inactive binding status.

- **Graphical 2D Analysis:**
  - Exact geometric feasible polygon calculation via **Convex Hull** and line intersection analysis.
  - Interactive **Plotly** visualization (zoom, pan, coordinate tooltips) and publication-grade **Matplotlib** rendering.
  - Feasible corner/extreme points extraction and objective value evaluation at every vertex.
  - Objective contour line ($Z^*$) and gradient direction vector display.

- **Sensitivity & "What-If" Analysis:**
  - Shadow prices (dual marginals) and variable reduced costs with plain-language economic interpretations in both English and Persian.
  - Numerical Re-Optimization ("What-If" tool): dynamically modify RHS values and compare actual $\Delta Z$ with predicted marginals ($\Delta b \times \lambda$).
  - Piecewise-linear sensitivity curve sweep ($Z^*$ vs RHS).

- **Bilingual Interface (English & Persian):**
  - One-click language switching between **English (LTR)** and **فارسی (Persian RTL)**.
  - Customized Persian typography using the Vazirmatn font family.

- **Official Report Export:**
  - Publication-ready **PDF reports** generated via **ReportLab** with problem formulations, optimal results, slack tables, and embedded high-resolution graphical plots.
  - Structured **CSV export** for data analysis.

- **Predefined Educational Examples:**
  - **Example 1:** Production Optimization (Standard 2D Maximize: $Z=2200$).
  - **Example 2:** Cost Minimization (2D Minimize with $\ge$ constraints: $Z=100$).
  - **Example 3:** Infeasible Problem (Contradictory constraints).
  - **Example 4:** Unbounded Problem (Infinite improvement).
  - **Example 5:** Three-Variable Blending Problem ($n=3$).
  - **Example 6:** Multiple Optimal Solutions (Alternative optima segment).

---

## 📁 3. Project Architecture

```
LP_Solver/
│
├── app.py                  # Main Streamlit graphical application and dashboard
├── solver.py               # SciPy HiGHS mathematical optimization engine
├── visualization.py        # 2D Feasible region geometry, Plotly & Matplotlib
├── sensitivity.py          # Dual marginals, What-If re-optimization, sensitivity curves
├── translations.py         # Bilingual localization (English & Persian) and RTL styling
├── validation.py           # Mathematical consistency and input validation
├── report_generator.py     # PDF (ReportLab) and CSV report generation
├── examples.py             # Predefined university educational LP problems
│
├── pytest.ini              # Pytest configuration
├── requirements.txt        # Pinned Python package dependencies
├── README.md               # Complete documentation and execution guide
│
└── tests/
    ├── test_solver.py         # Unit tests for mathematical correctness & edge cases
    ├── test_validation.py     # Unit tests for error handling and validation
    ├── test_sensitivity.py    # Unit tests for shadow prices and re-optimization
    ├── test_visualization.py  # Unit tests for feasible polygon geometry
    └── test_report.py         # Unit tests for PDF and CSV generation
```

---

## 🚀 4. Installation & Setup Instructions

### Prerequisites
- Python 3.11 or newer (Python 3.11, 3.12, 3.13, 3.14 supported).
- `pip` package manager.

### Step 1: Install Dependencies
Open your terminal or command prompt in the project directory and install the required libraries:

```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

The application will automatically open in your default browser at `http://localhost:8501`.

---

## 🧪 5. Automated Verification & Testing

The application includes a comprehensive automated test suite covering all mathematical requirements, edge cases, geometry calculations, and report generation:

```bash
pytest
```

To run with verbose output:

```bash
pytest -v
```

### Test Coverage Highlights:
- **Ground-Truth Verification:** Example 1 Production Optimization verified against exact theoretical values ($X_1=40, X_2=20, Z=2200$).
- **Constraint Signs:** Checks `<=`, `>=`, and `=` equality constraints.
- **Problem Dimensions:** Tests problems with 2 and 3+ variables.
- **Boundary Geometries:** Detects infeasible and unbounded models.
- **Variable Bounds:** Verifies unrestricted (free) variables and custom $[L_i, U_i]$ intervals.
- **Geometry Verification:** Tests bounded polygon extraction, vertical constraint lines, equality line segments, and empty regions.
- **Sensitivity:** Validates shadow prices and finite-difference numerical re-optimization.
- **Report Generation:** Tests byte-stream PDF compilation and CSV formatting.

---

## 📊 6. Theoretical Background

### Standard Form
A linear programming problem in standard minimization form:
$$\min_{x} \; c^T x \quad \text{subject to} \quad A_{ub} x \le b_{ub}, \quad A_{eq} x = b_{eq}, \quad l \le x \le u$$

For maximization problems:
$$\max_{x} \; c^T x \equiv -\min_{x} \; (-c)^T x$$

### Dual Marginals (Shadow Prices)
For constraint $i$, the shadow price $y_i^*$ represents:
$$y_i^* = \frac{\partial Z^*}{\partial b_i}$$
Within the allowable sensitivity range, relaxing a binding resource constraint by $\Delta b_i$ yields an objective improvement of $\Delta Z^* \approx y_i^* \cdot \Delta b_i$.

---

## 🎓 7. Academic Operations Research Project Suitability
This software is structured for undergraduate and graduate Operations Research (OR) course presentations, demonstrating software engineering best practices, separation of mathematical logic from UI presentation, and verified numerical stability.
