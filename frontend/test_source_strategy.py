from source_strategy import build_sourcing_plan, sourcing_plan_markdown


def test_sourcing_plan_keeps_source_audit_and_marks_missing_fallback():
    plan = build_sourcing_plan(
        {
            "sources": [
                {
                    "Source or dataset": "Paper inventory book",
                    "Origin category": "Physical / legacy records",
                    "Format or modality": "Handwritten entries",
                    "Availability": "Available",
                    "Owner or access contact": "Store manager",
                    "Coverage and frequency": "Daily, one store",
                    "Known quality gaps": "Dates may be inconsistent",
                    "Sensitive or confidential?": "No",
                    "Collection or access route": "Scan pages and review transcription",
                }
            ],
            "primary_collection_plan": "Use a one-week paper tally pilot.",
            "sharing_barriers": "None identified yet.",
            "privacy_requirements": "Exclude customer names.",
            "handling_protocol": "Double-check transcribed totals.",
        }
    )

    assert plan["sources"][0]["Origin category"] == "Physical / legacy records"
    assert plan["readiness"]["ready_to_plan_collection"] is False
    assert "Fallback for unavailable or insufficient data" in (
        plan["readiness"]["items_to_resolve"]
    )


def test_sourcing_plan_readiness_and_report_include_boundaries():
    phase1_profile = {
        "business_context": {"industry_or_domain": "Retail"},
        "problem_and_decision": {
            "problem_statement": "Stockouts",
            "decision_to_improve": "When to reorder",
        },
        "records_and_evidence": {"existing_records": "Paper logs"},
        "success_metrics": [],
    }
    plan = build_sourcing_plan(
        {
            "sources": [
                {
                    "Source or dataset": "No historical records",
                    "Origin category": "No existing records",
                    "Format or modality": "Not applicable",
                    "Availability": "Not yet collected",
                    "Owner or access contact": "Operations lead",
                    "Coverage and frequency": "Greenfield",
                    "Known quality gaps": "No baseline",
                    "Sensitive or confidential?": "Unknown / assess",
                    "Collection or access route": "Daily tally form",
                }
            ],
            "primary_collection_plan": "Start with daily counts.",
            "sharing_barriers": "No external sharing.",
            "privacy_requirements": "Collect no personal data.",
            "fallback_strategy": "Extend the pilot if initial coverage is low.",
            "handling_protocol": "Review completeness weekly.",
            "phase1_profile": phase1_profile,
        }
    )

    report = sourcing_plan_markdown(plan)
    assert plan["readiness"]["ready_to_plan_collection"] is True
    assert plan["phase1_context"] == {
        "business_context": {"industry_or_domain": "Retail"},
        "problem_and_decision": {
            "problem_statement": "Stockouts",
            "decision_to_improve": "When to reorder",
        },
        "records_and_evidence": {"existing_records": "Paper logs"},
        "success_metrics": [],
    }
    assert "Existing records from Phase 1:** Paper logs" in report
    assert "No historical records" in report
    assert "not been independently verified" in report
    assert "not a substitute for representative real-world evidence" in report
