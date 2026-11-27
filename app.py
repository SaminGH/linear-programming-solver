"""
Linear Programming Solver (LP Solver)
Main Streamlit application with bilingual support (English and Persian),
interactive dashboard, graphical analysis, and sensitivity experiments.
"""

import streamlit as st
import pandas as pd
import numpy as np

from solver import solve_lp, SolverResult
from visualization import create_matplotlib_plot, create_plotly_figure, compute_feasible_polygon, determine_plot_bounds
from sensitivity import interpret_shadow_price, interpret_reduced_cost, reoptimize_rhs, compute_rhs_sensitivity_curve
from translations import t, get_rtl_css
from validation import validate_lp_inputs
from report_generator import generate_pdf_report, generate_csv_report
from examples import EDUCATIONAL_EXAMPLES, get_example_by_id


# -----------------------------------------------------------------------------
# Configuration and Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="LP Solver | Linear Programming Solver",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
def clear_problem_widget_keys():
    """Clear session state keys for dynamic problem input widgets to prevent stale form values."""
    keys_to_clear = [
        k for k in list(st.session_state.keys())
        if k.startswith(("obj_coeff_", "con_", "bound_lb_", "bound_ub_", "bound_preset_"))
    ]
    for k in keys_to_clear:
        del st.session_state[k]

if "lang" not in st.session_state:
    st.session_state["lang"] = "en"  # "en" or "fa"

if "sense" not in st.session_state:
    st.session_state["sense"] = "maximize"

if "num_vars" not in st.session_state:
    st.session_state["num_vars"] = 2

if "c" not in st.session_state:
    st.session_state["c"] = [40.0, 30.0]

if "var_names" not in st.session_state:
    st.session_state["var_names"] = ["X1", "X2"]

if "bounds" not in st.session_state:
    st.session_state["bounds"] = [(0.0, None), (0.0, None)]

if "constraints" not in st.session_state:
    st.session_state["constraints"] = [
        {"name": "C1", "coeffs": [2.0, 1.0], "sign": "<=", "rhs": 100.0},
        {"name": "C2", "coeffs": [1.0, 2.0], "sign": "<=", "rhs": 80.0},
        {"name": "C3", "coeffs": [1.0, 1.0], "sign": "<=", "rhs": 60.0},
    ]

if "result" not in st.session_state:
    # Pre-solve default example
    st.session_state["result"] = solve_lp(
        st.session_state["sense"],
        st.session_state["c"],
        st.session_state["constraints"],
        st.session_state["bounds"],
        st.session_state["var_names"],
    )

if "active_nav" not in st.session_state:
    st.session_state["active_nav"] = "nav_definition"


# -----------------------------------------------------------------------------
# Sidebar: Language and Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌐 Language / زبان")
    lang_choice = st.radio(
        label="Select Language",
        options=["English", "فارسی (Persian)"],
        index=0 if st.session_state["lang"] == "en" else 1,
        label_visibility="collapsed"
    )
    current_lang = "fa" if "فارسی" in lang_choice else "en"
    if current_lang != st.session_state["lang"]:
        st.session_state["lang"] = current_lang
        st.rerun()

    st.markdown("---")
    st.markdown(f"## 🧭 {t('app_title', current_lang)}")

    nav_options = [
        ("nav_definition", "📝 " + t("nav_definition", current_lang)),
        ("nav_results", "📊 " + t("nav_results", current_lang)),
        ("nav_graphical", "📈 " + t("nav_graphical", current_lang)),
        ("nav_sensitivity", "🔬 " + t("nav_sensitivity", current_lang)),
        ("nav_examples", "📚 " + t("nav_examples", current_lang)),
        ("nav_about", "ℹ️ " + t("nav_about", current_lang)),
    ]

    selected_nav_tuple = st.radio(
        label="Navigation Menu",
        options=nav_options,
        format_func=lambda x: x[1],
        index=[k[0] for k in nav_options].index(st.session_state.get("active_nav", "nav_definition")),
        label_visibility="collapsed"
    )
    st.session_state["active_nav"] = selected_nav_tuple[0]

    st.markdown("---")
    st.caption("Operations Research | University Project Suite")
    st.caption("Solver Engine: SciPy HiGHS")


# Inject CSS for RTL or LTR
st.markdown(get_rtl_css(current_lang == "fa"), unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Module 1: Problem Definition
# -----------------------------------------------------------------------------
if st.session_state["active_nav"] == "nav_definition":
    st.title(f"📝 {t('nav_definition', current_lang)}")
    st.markdown(t("app_subtitle", current_lang))

    # Top Controls: Type, # of Variables, # of Constraints
    col_type, col_vars, col_cons = st.columns([1.2, 1, 1])

    with col_type:
        sense_idx = 0 if st.session_state["sense"] == "maximize" else 1
        sense_input = st.selectbox(
            t("opt_type", current_lang),
            options=[t("maximize", current_lang), t("minimize", current_lang)],
            index=sense_idx
        )
        st.session_state["sense"] = "maximize" if sense_input == t("maximize", current_lang) else "minimize"

    with col_vars:
        new_num_vars = st.number_input(
            t("num_vars", current_lang),
            min_value=2,
            max_value=20,
            value=int(st.session_state["num_vars"]),
            step=1
        )
        if new_num_vars != st.session_state["num_vars"]:
            old_n = st.session_state["num_vars"]
            st.session_state["num_vars"] = new_num_vars
            clear_problem_widget_keys()
            # Adjust c, bounds, var_names, constraint coeffs
            if new_num_vars > old_n:
                for i in range(old_n, new_num_vars):
                    st.session_state["var_names"].append(f"X{i+1}")
                    st.session_state["c"].append(1.0)
                    st.session_state["bounds"].append((0.0, None))
                for con in st.session_state["constraints"]:
                    con["coeffs"].extend([0.0] * (new_num_vars - old_n))
            else:
                st.session_state["var_names"] = st.session_state["var_names"][:new_num_vars]
                st.session_state["c"] = st.session_state["c"][:new_num_vars]
                st.session_state["bounds"] = st.session_state["bounds"][:new_num_vars]
                for con in st.session_state["constraints"]:
                    con["coeffs"] = con["coeffs"][:new_num_vars]
            st.rerun()

    with col_cons:
        new_num_cons = st.number_input(
            t("num_constraints", current_lang),
            min_value=1,
            max_value=30,
            value=len(st.session_state["constraints"]),
            step=1
        )
        if new_num_cons != len(st.session_state["constraints"]):
            old_m = len(st.session_state["constraints"])
            clear_problem_widget_keys()
            if new_num_cons > old_m:
                for j in range(old_m, new_num_cons):
                    st.session_state["constraints"].append({
                        "name": f"C{j+1}",
                        "coeffs": [1.0] * st.session_state["num_vars"],
                        "sign": "<=",
                        "rhs": 10.0
                    })
            else:
                st.session_state["constraints"] = st.session_state["constraints"][:new_num_cons]
            st.rerun()

    # Objective Function Section
    st.markdown(f"### 🎯 {t('obj_function', current_lang)}")
    obj_cols = st.columns(min(len(st.session_state["c"]), 6))
    for i in range(st.session_state["num_vars"]):
        col_target = obj_cols[i % len(obj_cols)]
        with col_target:
            val = st.number_input(
                f"c[{st.session_state['var_names'][i]}]",
                value=float(st.session_state["c"][i]),
                key=f"obj_coeff_{i}",
                step=1.0,
                format="%g"
            )
            st.session_state["c"][i] = val

    # Mathematical Formula Preview
    terms = []
    for i, cf in enumerate(st.session_state["c"]):
        vn = st.session_state["var_names"][i]
        if cf == 1:
            terms.append(f"{vn}")
        elif cf == -1:
            terms.append(f"-{vn}")
        else:
            terms.append(f"{cf:g}{vn}")
    formula_obj = " + ".join(terms).replace("+ -", "- ") if terms else "0"
    sense_math = "\\max" if st.session_state["sense"] == "maximize" else "\\min"
    st.latex(f"{sense_math} \\; Z = {formula_obj}")

    # Constraints Section
    st.markdown(f"### ⛓️ {t('constraints_section', current_lang)}")
    sign_options = ["<=", ">=", "="]

    for j, con in enumerate(st.session_state["constraints"]):
        cols = st.columns([1.2] + [1] * st.session_state["num_vars"] + [1, 1.2])
        with cols[0]:
            con_name = st.text_input(
                f"Name {j+1}",
                value=con.get("name", f"C{j+1}"),
                key=f"con_name_{j}",
                label_visibility="collapsed"
            )
            con["name"] = con_name

        for v_idx in range(st.session_state["num_vars"]):
            with cols[1 + v_idx]:
                cf_val = st.number_input(
                    f"{con_name}_{st.session_state['var_names'][v_idx]}",
                    value=float(con["coeffs"][v_idx]),
                    key=f"con_{j}_coeff_{v_idx}",
                    step=1.0,
                    format="%g",
                    label_visibility="collapsed"
                )
                con["coeffs"][v_idx] = cf_val

        with cols[1 + st.session_state["num_vars"]]:
            cur_sign_idx = sign_options.index(con.get("sign", "<="))
            s_val = st.selectbox(
                f"Sign {j+1}",
                options=sign_options,
                index=cur_sign_idx,
                key=f"con_sign_{j}",
                label_visibility="collapsed"
            )
            con["sign"] = s_val

        with cols[2 + st.session_state["num_vars"]]:
            rhs_val = st.number_input(
                f"RHS {j+1}",
                value=float(con.get("rhs", 0.0)),
                key=f"con_rhs_{j}",
                step=1.0,
                format="%g",
                label_visibility="collapsed"
            )
            con["rhs"] = rhs_val

    # Variable Bounds Section
    with st.expander(f"⚙️ {t('var_bounds_section', current_lang)}", expanded=False):
        cur_bounds = st.session_state.get("bounds", [])
        if all(b == (0.0, None) for b in cur_bounds):
            init_preset_idx = 0
        elif all(b == (None, None) for b in cur_bounds):
            init_preset_idx = 1
        else:
            init_preset_idx = 2

        bound_preset = st.radio(
            "Bound Type Preset",
            options=[
                t("bound_nonnegative", current_lang),
                t("bound_unrestricted", current_lang),
                t("bound_custom", current_lang)
            ],
            index=init_preset_idx,
            key="bound_preset_selector"
        )
        if bound_preset == t("bound_nonnegative", current_lang) and not all(b == (0.0, None) for b in cur_bounds):
            st.session_state["bounds"] = [(0.0, None) for _ in range(st.session_state["num_vars"])]
            clear_problem_widget_keys()
            st.rerun()
        elif bound_preset == t("bound_unrestricted", current_lang) and not all(b == (None, None) for b in cur_bounds):
            st.session_state["bounds"] = [(None, None) for _ in range(st.session_state["num_vars"])]
            clear_problem_widget_keys()
            st.rerun()
        elif bound_preset == t("bound_custom", current_lang):
            # Custom bounds inputs
            st.info("Set lower and upper limits. Leave empty for +/- infinity.")
            b_cols = st.columns(min(st.session_state["num_vars"], 4))
            for idx in range(st.session_state["num_vars"]):
                with b_cols[idx % len(b_cols)]:
                    st.markdown(f"**{st.session_state['var_names'][idx]}**")
                    lb_curr = st.session_state["bounds"][idx][0] if idx < len(st.session_state["bounds"]) else 0.0
                    ub_curr = st.session_state["bounds"][idx][1] if idx < len(st.session_state["bounds"]) else None
                    lb_str = "" if lb_curr is None else f"{lb_curr:g}"
                    ub_str = "" if ub_curr is None else f"{ub_curr:g}"

                    lb_in = st.text_input(f"Lower Bound {idx+1}", value=lb_str, key=f"bound_lb_{idx}")
                    ub_in = st.text_input(f"Upper Bound {idx+1}", value=ub_str, key=f"bound_ub_{idx}")
                    parsed_lb = float(lb_in.strip()) if lb_in.strip() != "" else None
                    parsed_ub = float(ub_in.strip()) if ub_in.strip() != "" else None
                    st.session_state["bounds"][idx] = (parsed_lb, parsed_ub)

    # Solve Button Action
    st.markdown("---")
    solve_btn = st.button(f"🚀 {t('solve_button', current_lang)}", type="primary", use_container_width=True)
    if solve_btn:
        res = solve_lp(
            sense=st.session_state["sense"],
            c=st.session_state["c"],
            constraints=st.session_state["constraints"],
            bounds=st.session_state["bounds"],
            var_names=st.session_state["var_names"]
        )
        st.session_state["result"] = res
        # Invalidate report and sweep caches
        st.session_state.pop("cached_pdf_key", None)
        st.session_state.pop("cached_csv_key", None)
        st.session_state.pop("cached_sweep_key", None)

        if res.success:
            st.success(f"{t('status_optimal', current_lang)}! Z* = {res.objective_value:.4f}")
            col_go1, _ = st.columns([1, 2])
            with col_go1:
                if st.button("📊 " + t("nav_results", current_lang), key="btn_view_results_now", type="secondary"):
                    st.session_state["active_nav"] = "nav_results"
                    st.rerun()
        elif res.status_label == "INFEASIBLE":
            st.error(t("status_infeasible", current_lang))
        elif res.status_label == "UNBOUNDED":
            st.warning(t("status_unbounded", current_lang))
        else:
            st.error(f"Solver Error: {res.message}")


# -----------------------------------------------------------------------------
# Module 2: Results & Analysis
# -----------------------------------------------------------------------------
elif st.session_state["active_nav"] == "nav_results":
    st.title(f"📊 {t('nav_results', current_lang)}")

    res: SolverResult = st.session_state.get("result")
    if res is None:
        st.warning("No optimization result found. Please click 'Solve' in Problem Definition.")
    else:
        # Status Card Banner
        if res.status_label == "OPTIMAL":
            st.success(f"### ✅ {t('status_optimal', current_lang)}")
        elif res.status_label == "INFEASIBLE":
            st.error(f"### ❌ {t('status_infeasible', current_lang)}\n\n{res.message}")
        elif res.status_label == "UNBOUNDED":
            st.warning(f"### ⚠️ {t('status_unbounded', current_lang)}\n\n{res.message}")
        else:
            st.error(f"### ⚠️ Solver Notice: {res.message}")

        # Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(label="Status", value=res.status_label)
        with m2:
            st.metric(
                label=t("opt_value", current_lang),
                value=f"{res.objective_value:.4f}" if res.objective_value is not None else "N/A"
            )
        with m3:
            st.metric(label=t("num_vars", current_lang), value=len(st.session_state["var_names"]))
        with m4:
            st.metric(label="Active Constraints", value=f"{len(res.active_constraints)} / {len(res.constraint_evaluations)}")

        if res.success:
            tab_vars, tab_cons, tab_export = st.tabs([
                f"📌 {t('var_table_title', current_lang)}",
                f"⛓️ {t('constraint_table_title', current_lang)}",
                f"📥 Export Reports"
            ])

            with tab_vars:
                var_rows = []
                for i, name in enumerate(st.session_state["var_names"]):
                    val = res.variable_values.get(name, 0.0)
                    lb, ub = st.session_state["bounds"][i]
                    rc = res.reduced_costs.get(name)
                    var_rows.append({
                        t("col_variable", current_lang): name,
                        t("col_value", current_lang): round(val, 6),
                        t("col_bounds", current_lang): f"[{'-∞' if lb is None else lb}, {'+∞' if ub is None else ub}]",
                        t("col_reduced_cost", current_lang): round(rc, 6) if rc is not None else "-"
                    })
                df_vars = pd.DataFrame(var_rows)
                st.dataframe(df_vars, use_container_width=True, hide_index=True)

            with tab_cons:
                con_rows = []
                for ev in res.constraint_evaluations:
                    status_str = t("active", current_lang) if ev.is_active else t("inactive", current_lang)
                    if ev.sign == "=":
                        status_str = t("satisfied", current_lang)
                    con_rows.append({
                        t("col_constraint", current_lang): ev.name,
                        "Expression": ev.expression_str,
                        t("col_lhs", current_lang): round(ev.lhs_value, 4),
                        t("col_sign", current_lang): ev.sign,
                        t("col_rhs", current_lang): round(ev.rhs_value, 4),
                        t("col_slack", current_lang): round(ev.slack_or_surplus, 4),
                        t("col_status", current_lang): status_str,
                        t("col_shadow_price", current_lang): round(ev.shadow_price, 4) if ev.shadow_price is not None else "-"
                    })
                df_cons = pd.DataFrame(con_rows)
                st.dataframe(df_cons, use_container_width=True, hide_index=True)

            with tab_export:
                st.markdown("### 📄 Export Official Reports")
                col_pdf, col_csv = st.columns(2)

                # Cache PDF generation to prevent blocking the UI on every tab click
                pdf_key = f"{id(res)}_{current_lang}"
                if st.session_state.get("cached_pdf_key") != pdf_key:
                    try:
                        st.session_state["cached_pdf_data"] = generate_pdf_report(
                            result=res,
                            c=st.session_state["c"],
                            constraints=st.session_state["constraints"],
                            bounds=st.session_state["bounds"],
                            var_names=st.session_state["var_names"],
                            language=current_lang
                        )
                        st.session_state["cached_pdf_key"] = pdf_key
                    except Exception as ex:
                        st.session_state["cached_pdf_data"] = None
                        st.session_state["pdf_error"] = str(ex)

                with col_pdf:
                    pdf_data = st.session_state.get("cached_pdf_data")
                    if pdf_data:
                        st.download_button(
                            label=f"📕 {t('export_pdf', current_lang)}",
                            data=pdf_data,
                            file_name="lp_solution_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    else:
                        st.error(f"PDF Generation note: {st.session_state.get('pdf_error', 'Unknown error')}")

                csv_key = f"{id(res)}"
                if st.session_state.get("cached_csv_key") != csv_key:
                    st.session_state["cached_csv_data"] = generate_csv_report(
                        result=res,
                        c=st.session_state["c"],
                        constraints=st.session_state["constraints"],
                        bounds=st.session_state["bounds"],
                        var_names=st.session_state["var_names"]
                    )
                    st.session_state["cached_csv_key"] = csv_key

                with col_csv:
                    st.download_button(
                        label=f"📊 {t('export_csv', current_lang)}",
                        data=st.session_state["cached_csv_data"],
                        file_name="lp_solution_summary.csv",
                        mime="text/csv",
                        use_container_width=True
                    )


# -----------------------------------------------------------------------------
# Module 3: Graphical Analysis (2D)
# -----------------------------------------------------------------------------
elif st.session_state["active_nav"] == "nav_graphical":
    st.title(f"📈 {t('nav_graphical', current_lang)}")

    res: SolverResult = st.session_state.get("result")
    n_vars = len(st.session_state["var_names"])

    if n_vars != 2:
        st.info(t("higher_dim_note", current_lang, n=n_vars))
    else:
        # 2-variable problem: full graphical analysis
        opt_pt = (res.variable_values[st.session_state["var_names"][0]], res.variable_values[st.session_state["var_names"][1]]) if (res and res.success) else None
        opt_z = res.objective_value if (res and res.success) else None

        # Compute plot bounds and feasible polygon ONCE for both plot and corner points table
        xmin, xmax, ymin, ymax = determine_plot_bounds(st.session_state["constraints"], st.session_state["bounds"], opt_pt)
        poly_verts, corner_pts = compute_feasible_polygon(
            st.session_state["constraints"], st.session_state["bounds"], (xmin, xmax, ymin, ymax)
        )

        plot_type = st.radio("Chart Engine", ["Interactive (Plotly)", "Static (Matplotlib)"], horizontal=True)

        if plot_type == "Interactive (Plotly)":
            fig_plotly = create_plotly_figure(
                sense=st.session_state["sense"],
                c=st.session_state["c"],
                constraints=st.session_state["constraints"],
                bounds=st.session_state["bounds"],
                optimal_point=opt_pt,
                optimal_obj=opt_z,
                var_names=st.session_state["var_names"],
                plot_bounds=(xmin, xmax, ymin, ymax),
                poly_vertices=poly_verts,
                corner_points=corner_pts
            )
            st.plotly_chart(fig_plotly, use_container_width=True)
        else:
            fig_mpl = create_matplotlib_plot(
                sense=st.session_state["sense"],
                c=st.session_state["c"],
                constraints=st.session_state["constraints"],
                bounds=st.session_state["bounds"],
                optimal_point=opt_pt,
                optimal_obj=opt_z,
                var_names=st.session_state["var_names"],
                plot_bounds=(xmin, xmax, ymin, ymax),
                poly_vertices=poly_verts,
                corner_points=corner_pts
            )
            st.pyplot(fig_mpl)
            import matplotlib.pyplot as plt
            plt.close(fig_mpl)  # Prevent Matplotlib memory leak!

        # Extreme / Corner Points Table
        st.markdown(f"### 📍 {t('corner_points_title', current_lang)}")

        if corner_pts:
            c_rows = []
            c1, c2 = st.session_state["c"][0], st.session_state["c"][1]
            for idx, pt in enumerate(corner_pts):
                z_at_pt = c1 * pt[0] + c2 * pt[1]
                is_opt = False
                if opt_pt is not None:
                    is_opt = (abs(pt[0] - opt_pt[0]) < 1e-4 and abs(pt[1] - opt_pt[1]) < 1e-4)

                c_rows.append({
                    "Point #": f"V{idx+1}",
                    st.session_state["var_names"][0]: round(pt[0], 4),
                    st.session_state["var_names"][1]: round(pt[1], 4),
                    "Z Value": round(z_at_pt, 4),
                    "Optimal?": "⭐ OPTIMAL" if is_opt else ""
                })
            st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("No feasible extreme points found (Feasible region is empty or out of bounds).")


# -----------------------------------------------------------------------------
# Module 4: Sensitivity Analysis
# -----------------------------------------------------------------------------
elif st.session_state["active_nav"] == "nav_sensitivity":
    st.title(f"🔬 {t('nav_sensitivity', current_lang)}")

    res: SolverResult = st.session_state.get("result")
    if res is None or not res.success:
        st.warning("Sensitivity analysis requires an optimal solution. Please solve a feasible, bounded problem.")
    else:
        st.markdown("### 1. Marginal Values & Shadow Prices")
        st.markdown("Shadow prices represent the marginal change in the optimal objective value per 1-unit increase in constraint RHS.")

        sp_cards = []
        for ev in res.constraint_evaluations:
            explanation = interpret_shadow_price(
                shadow_price=ev.shadow_price,
                sign=ev.sign,
                sense=res.optimization_type,
                constraint_name=ev.name,
                language=current_lang
            )
            with st.container():
                st.markdown(f"#### 🔹 {ev.name} (`{ev.expression_str}`)")
                c_sp, c_txt = st.columns([1, 3])
                with c_sp:
                    st.metric("Shadow Price (Dual)", f"{ev.shadow_price:.4f}" if ev.shadow_price is not None else "N/A")
                with c_txt:
                    st.info(explanation)

        st.markdown("---")
        st.markdown(f"### 2. {t('what_if_title', current_lang)}")
        st.markdown(t("what_if_desc", current_lang))

        con_names = [c.get("name", f"C{i+1}") for i, c in enumerate(st.session_state["constraints"])]
        col_c_sel, col_new_rhs, col_action = st.columns([1.5, 1.5, 1])

        with col_c_sel:
            chosen_c_name = st.selectbox(t("select_constraint", current_lang), con_names)
            chosen_idx = con_names.index(chosen_c_name)
            curr_rhs = st.session_state["constraints"][chosen_idx]["rhs"]

        with col_new_rhs:
            new_rhs_input = st.number_input(
                f"{t('new_rhs_val', current_lang)} (Current: {curr_rhs:g})",
                value=float(curr_rhs),
                step=1.0,
                format="%g"
            )

        with col_action:
            st.markdown("<br>", unsafe_allow_html=True)
            reopt_trigger = st.button(t("run_reopt", current_lang), type="primary")

        if reopt_trigger:
            reopt_res = reoptimize_rhs(
                sense=st.session_state["sense"],
                c=st.session_state["c"],
                constraints=st.session_state["constraints"],
                bounds=st.session_state["bounds"],
                constraint_index=chosen_idx,
                new_rhs=new_rhs_input,
                var_names=st.session_state["var_names"]
            )

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.metric("Original Z*", f"{reopt_res['base_objective']:.4f}")
            with rc2:
                st.metric("New Z* after RHS change", f"{reopt_res['new_objective']:.4f}")
            with rc3:
                delta_z = reopt_res['delta_objective']
                st.metric("Actual ΔZ", f"{delta_z:+.4f}" if delta_z is not None else "N/A")

            # Explanation of difference vs predicted
            pred_delta = reopt_res['predicted_delta']
            if pred_delta is not None and delta_z is not None:
                if reopt_res['linearity_holds']:
                    st.success(f"Linearity holds! Predicted ΔZ = {pred_delta:+.4f} matches actual ΔZ = {delta_z:+.4f}.")
                else:
                    st.warning(
                        f"RHS change exceeded allowable sensitivity range! "
                        f"Predicted ΔZ (based on local shadow price) was {pred_delta:+.4f}, "
                        f"but actual ΔZ is {delta_z:+.4f} due to basis change."
                    )

        # Sensitivity Sweep Chart
        st.markdown("---")
        st.markdown("### 3. Sensitivity Sweep Curve: Objective Z* vs RHS")
        sweep_key = f"sweep_{id(res)}_{chosen_idx}_{curr_rhs}"
        if st.session_state.get("cached_sweep_key") != sweep_key:
            st.session_state["cached_sweep_data"] = compute_rhs_sensitivity_curve(
                sense=st.session_state["sense"],
                c=st.session_state["c"],
                constraints=st.session_state["constraints"],
                bounds=st.session_state["bounds"],
                constraint_index=chosen_idx,
                delta_range=max(10.0, abs(curr_rhs) * 0.5),
                steps=21,
                var_names=st.session_state["var_names"],
                base_res=res
            )
            st.session_state["cached_sweep_key"] = sweep_key
        sweep_data = st.session_state["cached_sweep_data"]

        df_sweep = pd.DataFrame({
            "RHS": sweep_data["rhs_values"],
            "Z*": sweep_data["obj_values"]
        }).dropna()

        st.line_chart(df_sweep.set_index("RHS"))


# -----------------------------------------------------------------------------
# Module 5: Educational Examples
# -----------------------------------------------------------------------------
elif st.session_state["active_nav"] == "nav_examples":
    st.title(f"📚 {t('nav_examples', current_lang)}")
    st.markdown("Explore classic Operations Research benchmark problems:")

    for ex in EDUCATIONAL_EXAMPLES:
        with st.expander(f"📌 {ex['title_fa'] if current_lang == 'fa' else ex['title_en']}", expanded=False):
            st.markdown(ex["description_fa"] if current_lang == "fa" else ex["description_en"])
            
            # Formulation preview
            sense_tag = "\\max" if ex["sense"] == "maximize" else "\\min"
            obj_terms = [f"{ex['c'][i]:g}{ex['var_names'][i]}" for i in range(len(ex["c"]))]
            st.latex(f"{sense_tag} \\; Z = {' + '.join(obj_terms)}")
            st.markdown("**Subject to:**")
            for con in ex["constraints"]:
                c_str = " + ".join([f"{con['coeffs'][i]:g}{ex['var_names'][i]}" for i in range(len(con["coeffs"]))])
                st.latex(f"{c_str} {con['sign']} {con['rhs']:g}")

            if st.button(f"📥 Load & Solve '{ex['id']}'", key=f"btn_load_{ex['id']}"):
                clear_problem_widget_keys()
                import copy
                st.session_state["sense"] = ex["sense"]
                st.session_state["c"] = [float(x) for x in ex["c"]]
                st.session_state["num_vars"] = len(ex["c"])
                st.session_state["var_names"] = list(ex["var_names"])
                st.session_state["bounds"] = [tuple(b) for b in ex["bounds"]]
                st.session_state["constraints"] = copy.deepcopy(ex["constraints"])
                st.session_state["result"] = solve_lp(
                    ex["sense"], ex["c"], ex["constraints"], ex["bounds"], ex["var_names"]
                )
                # Invalidate report and sweep caches
                st.session_state.pop("cached_pdf_key", None)
                st.session_state.pop("cached_csv_key", None)
                st.session_state.pop("cached_sweep_key", None)
                st.session_state["active_nav"] = "nav_results"
                st.rerun()


# -----------------------------------------------------------------------------
# Module 6: About Project
# -----------------------------------------------------------------------------
elif st.session_state["active_nav"] == "nav_about":
    st.title(f"ℹ️ {t('nav_about', current_lang)}")

    if current_lang == "fa":
        st.markdown("""
        ### درباره پروژه حل‌کننده برنامه‌ریزی خطی (LP Solver)
        این نرم‌افزار یک سامانه جامع، حرفه‌ای و کاربرپسند برای مدل‌سازی، حل و تحلیل حساسیت مسائل **برنامه‌ریزی خطی (Linear Programming)** است که برای پروژه درس **تحقیق در عملیات (Operations Research)** طراحی و توسعه یافته است.

        #### مشخصات فنی:
        - **زبان برنامه‌نویسی:** Python 3.11+
        - **موتور بهینه‌سازی ریاضی:** SciPy با سالور قدرتمند **HiGHS** (متد interior point و dual simplex)
        - **رابط کاربری:** Streamlit با طراحی واکنش‌گرا و پشتیبانی کامل دوزبانه (فارسی و انگلیسی) و چیدمان راست به چپ (RTL)
        - **محاسبات عددی:** NumPy و Pandas
        - **رسم نمودارها:** Matplotlib و Plotly برای نمودارهای تعاملی ناحیه موجه
        - **تولید گزارشات رسمی:** ReportLab برای خروجی‌های PDF با کیفیت انتشاراتی و فرمت استاندارد CSV

        #### ویژگی‌های برجسته نرم‌افزار:
        1. پشتیبانی پویا از تعداد دلخواه متغیرهای تصمیم (۲ تا ۲۰ متغیر) و محدودیت‌ها.
        2. حل دقیق مسائل حداکثرسازی (Max) و حداقل‌سازی (Min).
        3. پشتیبانی از تمامی علائم محدودیت (`<=`, `>=`, `=`) و انواع کران‌های متغیر (غیرمنفی، غیرمثبت، آزاد در علامت، کران دلخواه).
        4. شناسایی دقیق وضعیت‌های بهینگی، ناموجهی (Infeasible) و نامحدودی (Unbounded).
        5. تحلیل هندسی دوبعدی و محاسبه دقیق رأس‌های ناحیه موجه با روش‌های محدب (Convex Hull).
        6. تحلیل حساسیت، محاسبه قیمت‌های سایه (Shadow Prices) و قیمت‌های کاهش‌یافته (Reduced Costs).
        7. ابزار تحلیل عددی سناریوهای فرضی (What-If Analysis) و رسم منحنی‌های حساسیت.
        """)
    else:
        st.markdown("""
        ### About Linear Programming Solver (LP Solver)
        This application is an institutional-grade, user-friendly software suite designed for modeling, solving, and performing sensitivity analysis on **Linear Programming (LP)** problems for **Operations Research** academic and practical curricula.

        #### Technology Stack:
        - **Programming Language:** Python 3.11+
        - **Mathematical Engine:** SciPy `scipy.optimize.linprog` with the **HiGHS** simplex & interior-point solver
        - **GUI Dashboard:** Streamlit with modern responsive design and bilingual support (English & Persian)
        - **Numerical Computing:** NumPy & Pandas
        - **Graphical Visualization:** Plotly & Matplotlib
        - **Report Generation:** ReportLab for publication-quality PDF export and CSV data export

        #### Core Capabilities:
        1. Dynamic configuration of decision variables (2 to 20 variables) and arbitrary linear constraints.
        2. Maximization and Minimization problems.
        3. All linear constraint signs (`<=`, `>=`, `=`).
        4. Custom variable bounds: Nonnegative, Nonpositive, Unrestricted, or bounded intervals.
        5. Detection of Infeasible and Unbounded problem geometries.
        6. Mathematically rigorous feasible region polygon construction (Convex Hull) and extreme point identification.
        7. Dual marginal analysis (Shadow prices & Reduced costs) with plain-language interpretations.
        8. Numerical Re-Optimization tool ("What-If" perturbation experiments) and piecewise-linear RHS sweep curve.
        """)
