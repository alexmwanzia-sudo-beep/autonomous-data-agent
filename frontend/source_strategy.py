import json

import pandas as pd
import streamlit as st


SOURCE_COLUMNS = [
    "Source or dataset",
    "Origin category",
    "Format or modality",
    "Availability",
    "Owner or access contact",
    "Coverage and frequency",
    "Known quality gaps",
    "Sensitive or confidential?",
    "Collection or access route",
]
SOURCE_CATEGORIES = [
    "Digitized internal records",
    "Physical / legacy records",
    "Manual observations / notes",
    "Digital primary collection",
    "Public / third-party source",
    "No existing records",
    "Other",
]
AVAILABILITY_OPTIONS = [
    "Available",
    "Permission needed",
    "Not yet collected",
    "Unavailable",
    "Unknown",
]


def build_sourcing_plan(values: dict) -> dict:
    sources = []
    for row in values.get("sources", []):
        source = {
            column: str(row.get(column, "") or "").strip()
            for column in SOURCE_COLUMNS
        }
        if any(source.values()):
            sources.append(source)

    barriers = str(values.get("sharing_barriers", "") or "").strip()
    privacy_requirements = str(
        values.get("privacy_requirements", "") or ""
    ).strip()
    fallback = str(values.get("fallback_strategy", "") or "").strip()
    primary_collection = str(
        values.get("primary_collection_plan", "") or ""
    ).strip()
    handling_protocol = str(values.get("handling_protocol", "") or "").strip()

    readiness_checks = {
        "At least one source or explicit no-records status": any(
            source["Source or dataset"]
            and source["Origin category"]
            and source["Availability"]
            for source in sources
        ),
        "Access permission and ownership considered": any(
            source["Owner or access contact"]
            and source["Availability"] in {"Available", "Permission needed"}
            for source in sources
        )
        or "permission" in barriers.casefold()
        or "no external" in barriers.casefold(),
        "Collection route documented": any(
            source["Collection or access route"] for source in sources
        )
        or bool(primary_collection),
        "Privacy and sharing risks considered": bool(privacy_requirements or barriers)
        or any(
            source["Sensitive or confidential?"]
            in {"No", "Unknown / assess", "Yes"}
            for source in sources
        ),
        "Fallback for unavailable or insufficient data": bool(fallback),
        "Handling and quality checks planned": bool(handling_protocol)
        or any(source["Known quality gaps"] for source in sources),
    }

    phase1_profile = values.get("phase1_profile")
    phase1_context = None
    if phase1_profile:
        phase1_context = {
            "business_context": phase1_profile["business_context"],
            "problem_and_decision": phase1_profile["problem_and_decision"],
            "records_and_evidence": phase1_profile["records_and_evidence"],
            "success_metrics": phase1_profile["success_metrics"],
        }

    return {
        "phase": "Phase 2: Sourcing Strategy",
        "phase1_context": phase1_context,
        "sources": sources,
        "primary_collection_plan": primary_collection,
        "sharing_barriers": barriers,
        "privacy_requirements": privacy_requirements,
        "fallback_strategy": fallback,
        "handling_protocol": handling_protocol,
        "readiness": {
            "ready_to_plan_collection": all(readiness_checks.values()),
            "checks": readiness_checks,
            "items_to_resolve": [
                label for label, completed in readiness_checks.items() if not completed
            ],
        },
        "limitations": [
            "Sources and access claims are user-provided and have not been independently verified.",
            "No external dataset or commercial provider has been searched for or vetted.",
            "No ingestion, OCR, anonymization, differential privacy, or synthetic data is performed by this planning module.",
            "Synthetic data, if considered, is for testing or provisional development and is not a substitute for representative real-world evidence.",
        ],
    }


def sourcing_plan_markdown(plan: dict) -> str:
    readiness = plan["readiness"]
    lines = [
        "# Phase 2: Sourcing Strategy",
        "",
        (
            "**Status:** Ready to plan collection"
            if readiness["ready_to_plan_collection"]
            else "**Status:** Draft — resolve the checklist items below"
        ),
        "",
        "## Source audit",
        "",
        "| Source | Origin | Format/modality | Availability | Owner/contact | Coverage/frequency | Quality gaps | Sensitive? | Access/collection route |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    if plan["sources"]:
        for source in plan["sources"]:
            cells = [
                source[column] or "Not provided"
                for column in SOURCE_COLUMNS
            ]
            lines.append(
                "| " + " | ".join(
                    value.replace("|", "\\|").replace("\n", " ")
                    for value in cells
                ) + " |"
            )
    else:
        lines.append("| No sources recorded | - | - | - | - | - | - | - | - |")

    lines.extend(["", "## Phase 1 context", ""])
    phase1_context = plan.get("phase1_context")
    if phase1_context:
        problem = phase1_context["problem_and_decision"]
        business = phase1_context["business_context"]
        evidence = phase1_context["records_and_evidence"]
        lines.extend(
            [
                f"- **Problem:** {problem['problem_statement'] or 'Not provided'}",
                f"- **Decision:** {problem['decision_to_improve'] or 'Not provided'}",
                f"- **Domain:** {business['industry_or_domain'] or 'Not provided'}",
                f"- **Existing records from Phase 1:** {evidence['existing_records'] or 'Not provided'}",
            ]
        )
    else:
        lines.append("No Phase 1 profile was available when this plan was saved.")

    lines.extend(
        [
            "",
            "## Primary collection plan",
            "",
            plan["primary_collection_plan"] or "Not provided",
            "",
            "## Data-sharing and privacy",
            "",
            f"- **Sharing barriers/trust concerns:** {plan['sharing_barriers'] or 'Not provided'}",
            f"- **Privacy/confidentiality requirements:** {plan['privacy_requirements'] or 'Not provided'}",
            "",
            "## Fallback strategy",
            "",
            plan["fallback_strategy"] or "Not provided",
            "",
            "## Handling and quality protocol",
            "",
            plan["handling_protocol"] or "Not provided",
            "",
            "## Readiness checklist",
            "",
        ]
    )
    lines.extend(
        f"- [{'x' if passed else ' '}] {label}"
        for label, passed in readiness["checks"].items()
    )
    lines.extend(["", "## Boundaries and verification notes", ""])
    lines.extend(f"- {limitation}" for limitation in plan["limitations"])
    return "\n".join(lines) + "\n"


def _phase1_context() -> str:
    profile = st.session_state.get("phase1_diagnostic_profile")
    if not profile:
        return ""
    context = profile["business_context"]
    decision = profile["problem_and_decision"]
    return (
        f"Problem: {decision['problem_statement'] or 'Not provided'}\n"
        f"Decision: {decision['decision_to_improve'] or 'Not provided'}\n"
        f"Domain: {context['industry_or_domain'] or 'Not provided'}\n"
        f"Existing records noted in Phase 1: "
        f"{profile['records_and_evidence']['existing_records'] or 'Not provided'}"
    )


def render_source_strategy() -> None:
    st.subheader("Phase 2: Sourcing strategy")
    st.write(
        "Audit what evidence exists, where it comes from, who controls it, and how "
        "it could be accessed or collected. This creates a plan; it does not fetch "
        "or ingest data."
    )
    context = _phase1_context()
    if context:
        with st.expander("Phase 1 context carried into sourcing", expanded=False):
            st.text(context)
    else:
        st.info(
            "No saved Phase 1 profile is available in this Streamlit session. "
            "You can still create a Phase 2 plan; describe the problem in its source notes."
        )

    with st.form("phase2_sourcing_form"):
        st.markdown("**Source audit**")
        st.caption(
            "Record each source separately. If no records exist, add a row and "
            "select “No existing records” so the cold-start plan is explicit."
        )
        initial_source = pd.DataFrame(
            [{column: "" for column in SOURCE_COLUMNS}],
            columns=SOURCE_COLUMNS,
        )
        sources = st.data_editor(
            initial_source,
            key="phase2_sources",
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            column_config={
                "Origin category": st.column_config.SelectboxColumn(
                    "Origin category",
                    options=SOURCE_CATEGORIES,
                    required=False,
                ),
                "Availability": st.column_config.SelectboxColumn(
                    "Availability",
                    options=AVAILABILITY_OPTIONS,
                    required=False,
                ),
                "Sensitive or confidential?": st.column_config.SelectboxColumn(
                    "Sensitive or confidential?",
                    options=["No", "Yes", "Unknown / assess"],
                    required=False,
                ),
            },
        )

        st.markdown("**Primary collection and access**")
        primary_collection = st.text_area(
            "If existing sources are insufficient, what should be collected and how? "
            "Consider records, paper scanning with human review, surveys, interviews, "
            "observation, counters, forms, or system logs.",
            max_chars=2000,
        )
        barriers = st.text_area(
            "What may prevent access or sharing (trust, competition, privacy, "
            "regulation, ownership, or staff burden)?",
            max_chars=1500,
        )
        privacy = st.text_area(
            "What data minimization, local-only handling, anonymization, access, "
            "retention, or deletion requirements need review?",
            max_chars=1500,
        )
        fallback = st.text_area(
            "If a source is unavailable, delayed, too small, or not representative, "
            "what is the fallback? Consider a small pilot or clearly labeled public "
            "proxy; do not treat synthetic data as real-world evidence.",
            max_chars=1500,
        )
        handling = st.text_area(
            "What collection, validation, and human-review steps are needed? "
            "For paper/OCR, include confidence review; for manual notes, standardize "
            "forms and definitions.",
            max_chars=1500,
        )
        submitted = st.form_submit_button(
            "Save Phase 2 sourcing strategy", type="primary"
        )

    if submitted:
        plan = build_sourcing_plan(
            {
                "sources": sources.to_dict("records"),
                "phase1_profile": st.session_state.get(
                    "phase1_diagnostic_profile"
                ),
                "primary_collection_plan": primary_collection,
                "sharing_barriers": barriers,
                "privacy_requirements": privacy,
                "fallback_strategy": fallback,
                "handling_protocol": handling,
            }
        )
        st.session_state["phase2_sourcing_plan"] = plan

    plan = st.session_state.get("phase2_sourcing_plan")
    if not plan:
        st.info("Save the source audit to create the Phase 2 plan.")
        return

    if plan["readiness"]["ready_to_plan_collection"]:
        st.success("Phase 2 is ready to inform collection planning.")
    else:
        st.warning(
            "Phase 2 is saved as a draft. Resolve the checklist items before "
            "treating it as a complete sourcing plan."
        )
    st.markdown(sourcing_plan_markdown(plan))
    st.download_button(
        "Download Phase 2 plan (JSON)",
        json.dumps(plan, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="phase2_sourcing_strategy.json",
        mime="application/json",
        key="phase2_download_json",
    )
    st.download_button(
        "Download Phase 2 report (Markdown)",
        sourcing_plan_markdown(plan).encode("utf-8"),
        file_name="phase2_sourcing_strategy.md",
        mime="text/markdown",
        key="phase2_download_markdown",
    )
    if plan["sources"]:
        st.download_button(
            "Download source inventory (CSV)",
            pd.DataFrame(plan["sources"], columns=SOURCE_COLUMNS)
            .to_csv(index=False)
            .encode("utf-8-sig"),
            file_name="phase2_source_inventory.csv",
            mime="text/csv",
            key="phase2_download_inventory",
        )
