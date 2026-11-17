import json

import pandas as pd
import streamlit as st


METRIC_COLUMNS = [
    "KPI",
    "Category",
    "Unit",
    "Current baseline",
    "Target",
    "Financial or operational impact",
]
METRIC_CATEGORIES = ["Business", "Financial", "Operational"]


def _lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def _answered(*values: str) -> bool:
    return all(value.strip() for value in values)


def build_diagnostic_profile(values: dict) -> dict:
    metrics = [
        {
            column: str(row.get(column, "") or "").strip()
            for column in METRIC_COLUMNS
        }
        for row in values.get("metrics", [])
        if any(str(value or "").strip() for value in row.values())
    ]
    profile = {
        "phase": "Phase 1: Diagnostic Discovery",
        "business_context": {
            "industry_or_domain": values.get("industry_or_domain", "").strip(),
            "operating_context": values.get("operating_context", "").strip(),
            "operational_scope": values.get("operational_scope", "").strip(),
            "daily_volume": values.get("daily_volume", "").strip(),
            "operating_cadence": values.get("operating_cadence", "").strip(),
        },
        "problem_and_decision": {
            "problem_statement": values.get("problem_statement", "").strip(),
            "decision_to_improve": values.get("decision_to_improve", "").strip(),
            "stakeholders": _lines(values.get("stakeholders", "")),
            "entities": _lines(values.get("entities", "")),
        },
        "success_metrics": metrics,
        "records_and_evidence": {
            "existing_records": values.get("existing_records", "").strip(),
            "records_owners_or_users": values.get("records_owners_or_users", "").strip(),
        },
        "constraints": {
            "timeline": values.get("timeline", "").strip(),
            "budget": values.get("budget", "").strip(),
            "technology_or_hardware": values.get("technology_or_hardware", "").strip(),
            "staff_capacity": values.get("staff_capacity", "").strip(),
            "confidentiality_and_privacy": values.get(
                "confidentiality_and_privacy", ""
            ).strip(),
        },
        "decision_criteria": {
            "minimum_analysis_performance": values.get(
                "minimum_analysis_performance", ""
            ).strip(),
            "acceptable_error_or_uncertainty": values.get(
                "acceptable_error_or_uncertainty", ""
            ).strip(),
            "operational_action_thresholds": values.get(
                "operational_action_thresholds", ""
            ).strip(),
            "roi_breakeven_and_timeframe": values.get(
                "roi_breakeven_and_timeframe", ""
            ).strip(),
            "mvp_success_criteria": values.get("mvp_success_criteria", "").strip(),
        },
    }

    readiness_checks = {
        "Business and operating context": _answered(
            *profile["business_context"].values()
        ),
        "Problem and decision": _answered(
            profile["problem_and_decision"]["problem_statement"],
            profile["problem_and_decision"]["decision_to_improve"],
        ),
        "Stakeholders and entities": bool(
            profile["problem_and_decision"]["stakeholders"]
            and profile["problem_and_decision"]["entities"]
        ),
        "KPI with category, unit, baseline, target, and impact": any(
            _answered(*(metric[column] for column in METRIC_COLUMNS))
            for metric in metrics
        ),
        "Records and their owners/users": _answered(
            *profile["records_and_evidence"].values()
        ),
        "Operational constraints": _answered(*profile["constraints"].values()),
        "Performance, error tolerance, action triggers, ROI, and MVP criteria": (
            _answered(*profile["decision_criteria"].values())
        ),
    }
    profile["readiness"] = {
        "ready_to_inform_sourcing": all(readiness_checks.values()),
        "checks": readiness_checks,
        "items_to_resolve": [
            label for label, completed in readiness_checks.items() if not completed
        ],
    }
    return profile


def diagnostic_profile_markdown(profile: dict) -> str:
    context = profile["business_context"]
    decision = profile["problem_and_decision"]
    evidence = profile["records_and_evidence"]
    constraints = profile["constraints"]
    criteria = profile["decision_criteria"]

    def show(value: str) -> str:
        return value or "Not provided"

    metric_lines = [
        "| {KPI} | {Category} | {Unit} | {Current baseline} | {Target} | {Financial or operational impact} |".format(
            **{
                key: (metric[key] or "Not provided").replace("|", "\\|").replace("\n", " ")
                for key in METRIC_COLUMNS
            }
        )
        for metric in profile["success_metrics"]
    ]
    if not metric_lines:
        metric_lines = ["| Not provided | - | - | - | - | - |"]

    readiness = profile["readiness"]
    unresolved = (
        "\n".join(f"- {item}" for item in readiness["items_to_resolve"])
        or "- None identified in the Phase 1 checklist."
    )
    return (
        "# Phase 1: Diagnostic Discovery\n\n"
        f"**Status:** {'Ready to inform sourcing' if readiness['ready_to_inform_sourcing'] else 'Draft — resolve the checklist items below'}\n\n"
        "## Operational profile\n\n"
        f"- **Industry/domain:** {show(context['industry_or_domain'])}\n"
        f"- **Operating context:** {show(context['operating_context'])}\n"
        f"- **Operational scope:** {show(context['operational_scope'])}\n"
        f"- **Daily volume:** {show(context['daily_volume'])}\n"
        f"- **Operating cadence:** {show(context['operating_cadence'])}\n\n"
        "## Problem and decision matrix\n\n"
        f"- **Problem or inefficiency:** {show(decision['problem_statement'])}\n"
        f"- **Decision to improve:** {show(decision['decision_to_improve'])}\n"
        f"- **Stakeholders:** {', '.join(decision['stakeholders']) or 'Not provided'}\n"
        f"- **Entities:** {', '.join(decision['entities']) or 'Not provided'}\n\n"
        "## Success metrics\n\n"
        "| KPI | Category | Unit | Current baseline | Target | Financial or operational impact |\n"
        "|---|---|---|---|---|---|\n"
        + "\n".join(metric_lines)
        + "\n\n"
        "## Existing records and evidence\n\n"
        f"- **Records or evidence available:** {show(evidence['existing_records'])}\n"
        f"- **Who creates or uses them:** {show(evidence['records_owners_or_users'])}\n\n"
        "## Constraints\n\n"
        f"- **Timeline:** {show(constraints['timeline'])}\n"
        f"- **Budget:** {show(constraints['budget'])}\n"
        f"- **Technology/hardware:** {show(constraints['technology_or_hardware'])}\n"
        f"- **Staff capacity:** {show(constraints['staff_capacity'])}\n"
        f"- **Confidentiality/privacy:** {show(constraints['confidentiality_and_privacy'])}\n\n"
        "## Decision criteria and thresholds\n\n"
        f"- **Minimum analysis/model performance:** {show(criteria['minimum_analysis_performance'])}\n"
        f"- **Acceptable error or uncertainty:** {show(criteria['acceptable_error_or_uncertainty'])}\n"
        f"- **Operational thresholds/action triggers:** {show(criteria['operational_action_thresholds'])}\n"
        f"- **ROI/breakeven and timeframe:** {show(criteria['roi_breakeven_and_timeframe'])}\n"
        f"- **MVP success criteria:** {show(criteria['mvp_success_criteria'])}\n\n"
        "## Items to resolve before sourcing\n\n"
        f"{unresolved}\n\n"
        "_This profile records user-provided information. It does not independently verify business, financial, or regulatory claims._\n"
    )


def render_diagnostic_discovery() -> None:
    st.subheader("Phase 1: Diagnostic discovery")
    st.write(
        "Describe the operating problem, decision, success measures, available "
        "evidence, and constraints. Use “Unknown” where you do not yet have an "
        "answer so the checklist can distinguish unknowns from unanswered items."
    )
    with st.form("phase1_diagnostic_form"):
        st.markdown("**Business and operating context**")
        industry = st.text_input("Industry or business domain")
        operating_context = st.text_area(
            "What does the operation do, and in what setting?",
            max_chars=1500,
        )
        scope = st.text_input("Operational scope (team, sites, products, or process)")
        volume_col, cadence_col = st.columns(2)
        daily_volume = volume_col.text_input(
            "Approximate daily transaction/activity volume"
        )
        cadence = cadence_col.text_input("Operating cadence (e.g. daily, seasonal)")

        st.markdown("**Problem, decision, and participants**")
        problem = st.text_area(
            "What operational friction, inefficiency, or loss should be understood?",
            max_chars=2000,
        )
        decision = st.text_area(
            "What specific decision or action should better evidence improve?",
            max_chars=1500,
        )
        stakeholders = st.text_area(
            "Who is affected or involved? List stakeholders, one per line.",
            max_chars=1000,
        )
        entities = st.text_area(
            "Which entities matter (e.g. customers, products, suppliers, transactions)? "
            "List one per line.",
            max_chars=1000,
        )

        st.markdown("**Business and financial success measures**")
        st.caption(
            "Complete each KPI row; mark unknown values as “Unknown” rather than estimating."
        )
        metrics = st.data_editor(
            pd.DataFrame(
                [{column: "" for column in METRIC_COLUMNS}],
                columns=METRIC_COLUMNS,
            ),
            key="phase1_metrics",
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            column_config={
                "Category": st.column_config.SelectboxColumn(
                    "Category",
                    options=METRIC_CATEGORIES + ["Unknown"],
                    required=False,
                )
            },
        )
        metric_rows = metrics.to_dict("records")

        st.markdown("**Existing records and evidence**")
        existing_records = st.text_area(
            "What records or evidence are currently available—or explicitly state none/unknown?",
            max_chars=1500,
        )
        records_owners = st.text_input(
            "Who creates, maintains, or uses those records?"
        )

        st.markdown("**Constraints and decision criteria**")
        timeline = st.text_input("Timeline or deadline")
        budget = st.text_input("Budget or resource limit")
        technology = st.text_input("Available technology, hardware, or systems")
        staff_capacity = st.text_input("Staff capacity or technical skills")
        privacy = st.text_area(
            "Confidentiality, privacy, access, or data-sharing requirements",
            max_chars=1200,
        )
        performance = st.text_input(
            "Minimum analysis/model performance needed to act (or Unknown)"
        )
        error = st.text_input(
            "Acceptable error or uncertainty (and its business consequence)"
        )
        action_thresholds = st.text_area(
            "Operational thresholds or action triggers (or Unknown)",
            max_chars=1200,
        )
        roi = st.text_input("ROI/breakeven requirement and acceptable timeframe")
        mvp = st.text_area(
            "What measurable result would make the pilot/MVP successful?",
            max_chars=1200,
        )
        submitted = st.form_submit_button(
            "Save Phase 1 diagnostic", type="primary"
        )

    if submitted:
        profile = build_diagnostic_profile(
            {
                "industry_or_domain": industry,
                "operating_context": operating_context,
                "operational_scope": scope,
                "daily_volume": daily_volume,
                "operating_cadence": cadence,
                "problem_statement": problem,
                "decision_to_improve": decision,
                "stakeholders": stakeholders,
                "entities": entities,
                "metrics": metric_rows,
                "existing_records": existing_records,
                "records_owners_or_users": records_owners,
                "timeline": timeline,
                "budget": budget,
                "technology_or_hardware": technology,
                "staff_capacity": staff_capacity,
                "confidentiality_and_privacy": privacy,
                "minimum_analysis_performance": performance,
                "acceptable_error_or_uncertainty": error,
                "operational_action_thresholds": action_thresholds,
                "roi_breakeven_and_timeframe": roi,
                "mvp_success_criteria": mvp,
            }
        )
        st.session_state["phase1_diagnostic_profile"] = profile

    profile = st.session_state.get("phase1_diagnostic_profile")
    if not profile:
        st.info("Fill in the diagnostic and save it to create the Phase 1 artifacts.")
        return

    if profile["readiness"]["ready_to_inform_sourcing"]:
        st.success("Phase 1 is ready to inform the sourcing strategy.")
    else:
        st.warning(
            "Phase 1 is saved as a draft. The sourcing checklist below shows "
            "important items that are not yet recorded."
        )
    st.markdown(diagnostic_profile_markdown(profile))
    st.download_button(
        "Download Phase 1 profile (JSON)",
        json.dumps(profile, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="phase1_operational_profile.json",
        mime="application/json",
        key="phase1_download_json",
    )
    st.download_button(
        "Download Phase 1 brief (Markdown)",
        diagnostic_profile_markdown(profile).encode("utf-8"),
        file_name="phase1_diagnostic_brief.md",
        mime="text/markdown",
        key="phase1_download_markdown",
    )
