from html import escape

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import adip_ui
from analysis_recommendations import data_readiness_score

PROFILE_TAB_BY_VIEW = {
    1: "Dataset-specific analysis",
    2: "Preview & schema",
    3: "Meaning of columns",
    4: "Quality & validation",
    5: "Hygiene quick fixes",
    6: "Numeric diagnostics",
    7: "Categorical features",
    8: "Missingness & dynamics",
    9: "Correlation",
    10: "Target screening",
    11: "Conditional relationships",
    12: "Bivariate explorer",
    13: "Time & target",
    14: "Anomalies",
    15: "Cohort comparison",
    16: "Model readiness",
    17: "Context & privacy",
    18: "Dynamic analysis",
}

PROFILE_ANCHOR_BY_VIEW = {
    1: "analysis-specific",
    2: "analysis-preview",
    3: "analysis-meaning",
    4: "analysis-quality",
    5: "analysis-hygiene",
    6: "analysis-numeric",
    7: "analysis-categorical",
    8: "analysis-missingness",
    9: "analysis-correlation",
    10: "analysis-statistics",
    11: "analysis-conditional",
    12: "analysis-bivariate",
    13: "analysis-time-target",
    14: "analysis-anomalies",
    15: "analysis-cohorts",
    16: "analysis-readiness",
    17: "analysis-privacy",
    18: "analysis-brief",
}


VIEWS = [
    ("Upload", "Load a CSV, check it, and generate the profile."),
    ("Dataset-specific analysis", "Suggestions built from this file’s own signals."),
    ("Preview & schema", "Spot malformed values, wrong types and row-level problems."),
    ("Meaning of columns", "Detect numbers, dates, ranges, categories, IDs and units stored as text."),
    ("Quality & validation", "Deterministic findings, plus rules that reflect your business."),
    ("Hygiene quick fixes", "Safe fixes, previewed on a copy."),
    ("Numeric diagnostics", "How each numeric column behaves."),
    ("Categorical features", "Cardinality, frequency and label problems."),
    ("Missingness & dynamics", "Where values are missing and how gaps combine."),
    ("Correlation", "How numeric columns move together."),
    ("Target screening", "Compare every field with one outcome."),
    ("Conditional relationships", "Adjusted feature-to-target links."),
    ("Bivariate explorer", "Pairwise views, chosen by field types."),
    ("Time & target", "Trends over time, and how the target behaves."),
    ("Anomalies", "Unusual combinations of numeric fields."),
    ("Cohort comparison", "Do two groups differ in data support?"),
    ("Model readiness", "Screen an outcome without training anything."),
    ("Context & privacy", "What the coach needs to know, and what it must not see."),
    ("Dynamic analysis", "Synthesize collected findings and suggest follow-up analyses."),
]

GROUPS = (
    ("Upload", (0,)),
    ("Overview & Health", (1, 2, 3, 4, 5)),
    ("Distributions & Features", (6, 7, 8, 9)),
    ("Relationships & Anomalies", (10, 11, 12, 13, 14, 15)),
    ("AI Coach & Export", (16, 17, 18)),
)


def _dataset_stats() -> tuple[str, str, str, str, str, int]:
    dataset = st.session_state.get("uploaded_dataset")
    profile = st.session_state.get("profile")
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        return "—", "—", "—", "—", "—", 0

    missingness = float(dataset.isna().to_numpy().sum()) / max(dataset.size, 1) * 100
    duplicates = int(dataset.duplicated().sum())
    readiness = data_readiness_score(dataset)
    readiness = max(0, min(100, int(readiness)))
    return (
        f"{len(dataset):,}",
        f"{len(dataset.columns):,}",
        f"{missingness:.1f}%",
        f"{duplicates:,}",
        f"{readiness}/100" if isinstance(profile, dict) else "—",
        readiness if isinstance(profile, dict) else 0,
    )


def _render_navigation(active: int) -> None:
    st.sidebar.markdown(
        '<div class="adip-brand">ADIP <span>/ Analysis</span></div>',
        unsafe_allow_html=True,
    )
    for group_number, (group, indices) in enumerate(GROUPS, start=1):
        st.sidebar.markdown(
            f'<div class="adip-gh"><em>{group_number}</em>{escape(group)}</div>',
            unsafe_allow_html=True,
        )
        for index in indices:
            label = VIEWS[index][0]
            key = f"navon_{index}" if index == active else f"nav_{index}"
            if st.sidebar.button(label, key=key, use_container_width=True):
                st.session_state["analysis_view"] = index
                st.rerun()


def render(render_chat=None, render_upload=None, render_profile=None) -> None:
    adip_ui.load_theme()
    view_index = st.session_state.get("analysis_view", 0)
    if not isinstance(view_index, int) or not 0 <= view_index < len(VIEWS):
        view_index = 0
        st.session_state["analysis_view"] = view_index

    _render_navigation(view_index)
    rows, columns, missingness, duplicates, readiness, ring_value = _dataset_stats()
    with st.container(key="kpibar"):
        kpis = st.columns([1, 1, 1, 1, 1, 0.55])
        values = (
            adip_ui.kpi(rows, "Rows"),
            adip_ui.kpi(columns, "Columns"),
            adip_ui.kpi(missingness, "Missingness", "w"),
            adip_ui.kpi(duplicates, "Exact duplicates", "r"),
            adip_ui.kpi(readiness, "Readiness (heuristic)"),
            (
                '<div class="adip-ring" style="--adip-progress:'
                f'{ring_value * 3.6:.1f}deg"><i>{ring_value}</i></div>'
            ),
        )
        for column, markup in zip(kpis, values):
            with column:
                st.markdown(markup, unsafe_allow_html=True)

    title, subtitle = VIEWS[view_index]
    st.markdown(
        f"<h1>{escape(title)}</h1><p style='color:var(--mu);margin:0 0 16px'>"
        f"{escape(subtitle)}</p>",
        unsafe_allow_html=True,
    )
    if view_index == 0 and render_upload is not None:
        render_upload()
    elif (
        view_index > 0
        and render_profile is not None
        and isinstance(st.session_state.get("profile"), dict)
        and isinstance(st.session_state.get("uploaded_dataset"), pd.DataFrame)
    ):
        render_profile(
            st.session_state["profile"],
            st.session_state["uploaded_dataset"],
            show_sidebar_chat=False,
            analysis_view=view_index,
        )
        tab_label = PROFILE_TAB_BY_VIEW[view_index]
        anchor_id = PROFILE_ANCHOR_BY_VIEW[view_index]
        components.html(
            f"""
            <script>
            const doc = window.parent.document;
            const tab = Array.from(doc.querySelectorAll('button[data-baseweb="tab"]'))
                .find((item) => item.innerText.trim() === "{tab_label}");
            if (tab && tab.getAttribute("aria-selected") !== "true") tab.click();
            const tabList = tab && tab.closest('[role="tablist"]');
            if (tabList) tabList.style.display = "none";
            window.setTimeout(() => {{
                const anchor = doc.getElementById("{anchor_id}");
                if (anchor) anchor.scrollIntoView({{behavior: "smooth", block: "start"}});
            }}, 50);
            </script>
            """,
            height=0,
        )
    else:
        st.markdown(
            adip_ui.empty("Upload a CSV and generate its profile to open this analysis."),
            unsafe_allow_html=True,
        )
        if view_index > 0 and st.button("Go to Upload", key="analysis_go_to_upload"):
            st.session_state["analysis_view"] = 0
            st.rerun()

    st.markdown("---")
    st.caption(f"Analysis step {view_index + 1} of {len(VIEWS)}")
    st.progress((view_index + 1) / len(VIEWS))
    previous, next_view = st.columns(2)
    with previous:
        if st.button(
            "Previous analysis",
            disabled=view_index == 0,
            key="analysis_previous",
        ):
            st.session_state["analysis_view"] = view_index - 1
            st.rerun()
    with next_view:
        if st.button(
            "Next analysis",
            disabled=view_index == len(VIEWS) - 1,
            key="analysis_next",
            type="primary",
        ):
            st.session_state["analysis_view"] = view_index + 1
            st.rerun()

    if st.button(
        "Ask ADIP",
        key="fab",
        type="primary",
        help="Ask about the sanitized profile. Raw rows are never sent.",
    ):
        st.session_state["analysis_dock_open"] = not st.session_state.get(
            "analysis_dock_open", False
        )
    if st.session_state.get("analysis_dock_open"):
        with st.container(key="dock"):
            st.markdown("**Ask ADIP**")
            st.caption("Uses the sanitized profile, never raw rows.")
            profile = st.session_state.get("profile")
            if isinstance(profile, dict) and render_chat is not None:
                render_chat(profile)
            else:
                st.markdown(
                    adip_ui.empty("Generate a data profile before asking ADIP."),
                    unsafe_allow_html=True,
                )
