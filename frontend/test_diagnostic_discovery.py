from diagnostic_discovery import (
    build_diagnostic_profile,
    diagnostic_profile_markdown,
)


def test_build_diagnostic_profile_keeps_unknowns_and_marks_missing_criteria():
    profile = build_diagnostic_profile(
        {
            "problem_statement": "Stockouts are frequent.",
            "decision_to_improve": "When to reorder.",
            "metrics": [
                {
                    "KPI": "Stockout rate",
                    "Category": "Operational",
                    "Unit": "%",
                    "Current baseline": "Unknown",
                    "Target": "Below 5%",
                    "Financial or operational impact": "Lost sales",
                },
                {
                    "KPI": "",
                    "Category": "",
                    "Unit": "",
                    "Current baseline": "",
                    "Target": "",
                    "Financial or operational impact": "",
                },
            ],
            "stakeholders": "Store staff\nSupplier",
            "existing_records": "Paper inventory book",
        }
    )

    assert profile["success_metrics"] == [
        {
            "KPI": "Stockout rate",
            "Category": "Operational",
            "Unit": "%",
            "Current baseline": "Unknown",
            "Target": "Below 5%",
            "Financial or operational impact": "Lost sales",
        }
    ]
    assert profile["problem_and_decision"]["stakeholders"] == [
        "Store staff",
        "Supplier",
    ]
    assert profile["readiness"]["ready_to_inform_sourcing"] is False
    assert (
        "Performance, error tolerance, action triggers, ROI, and MVP criteria"
        in profile["readiness"]["items_to_resolve"]
    )


def test_diagnostic_profile_ready_and_markdown_records_decisions_and_unknowns():
    profile = build_diagnostic_profile(
        {
            "industry_or_domain": "Retail",
            "operating_context": "Neighborhood shop.",
            "operational_scope": "One store.",
            "daily_volume": "About 50 transactions.",
            "operating_cadence": "Daily.",
            "problem_statement": "Stockouts are frequent.",
            "decision_to_improve": "When to reorder.",
            "stakeholders": "Store staff",
            "entities": "Products",
            "metrics": [
                {
                    "KPI": "Stockout rate",
                    "Category": "Operational",
                    "Unit": "%",
                    "Current baseline": "Unknown",
                    "Target": "Below 5%",
                    "Financial or operational impact": "Lost sales",
                }
            ],
            "existing_records": "Paper inventory book; no digital POS.",
            "records_owners_or_users": "Store manager.",
            "timeline": "Three months.",
            "budget": "Unknown",
            "technology_or_hardware": "Smartphone.",
            "staff_capacity": "One hour per day.",
            "confidentiality_and_privacy": "No customer identifiers.",
            "minimum_analysis_performance": "Unknown",
            "acceptable_error_or_uncertainty": "Unknown",
            "operational_action_thresholds": "Reorder when stock is low.",
            "roi_breakeven_and_timeframe": "Unknown",
            "mvp_success_criteria": "Pilot lowers stockouts without exceeding budget.",
        }
    )

    brief = diagnostic_profile_markdown(profile)

    assert profile["readiness"]["ready_to_inform_sourcing"] is True
    assert "Ready to inform sourcing" in brief
    assert "Current baseline" in brief
    assert "Unknown" in brief
    assert "Pilot lowers stockouts" in brief
    assert "does not independently verify" in brief
