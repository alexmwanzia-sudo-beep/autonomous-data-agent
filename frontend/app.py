from io import BytesIO
import hashlib
from html import escape
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

from analysis_advanced import (
    cohort_comparison,
    model_readiness,
    multivariate_anomaly_screen,
)
from causal_analysis import map_conditional_target_relationships
from analysis_statistics import screen_target_associations
from analysis_time_series import analyze_time_series
from analysis_recommendations import (
    build_analysis_recommendations,
    coerce_currency_columns,
    coerce_year_columns,
    data_readiness_score,
    parse_analysis_dates,
)
from analysis_findings import collect_analysis_findings
from analysis_followups import run_dynamic_follow_up
from analysis_semantics import build_column_meaning_findings
from cleaning import (
    apply_cleaning_actions,
    apply_stage1_actions,
    apply_reviewed_action,
    build_comparison_report,
    build_data_dictionary,
    build_baseline_report,
    detect_stage_issues,
    detect_stage1_issues,
    quality_metrics,
)
from data_preparation import render_data_preparation
from descriptive_analysis import (
    render_descriptive_analysis as render_descriptive_analytics,
)
from post_analysis_diagnostics import (
    render_supporting_profile_signals,
)
from modeling_workflow import (
    MODEL_METRICS,
    VALIDATION_STRATEGIES,
    build_problem_card,
    date_column_candidates,
    suggest_task_type,
)

API_BASE_URL = os.getenv("AGENT_API_URL", "http://localhost:8000").rstrip("/")
PAGES = (
    "Analysis",
    "Post-Analysis Diagnostics",
    "Descriptive Analysis",
    "Research and Data Collection",
    "Cleaning",
    "Reason & Modeling",
)


def explain_to_user(message: str) -> None:
    st.info(f"**Interpretation:** {message}")


def render_adip_theme() -> None:
    """Apply the shared navy-and-teal visual system to ADIP workspaces."""
    st.markdown(
        """
        <style>
        :root {
            --adip-bg: #0b1425;
            --adip-panel: #12243a;
            --adip-panel-soft: #152840;
            --adip-border: #294563;
            --adip-text: #e7eefb;
            --adip-muted: #91a8c4;
            --adip-teal: #35d4c0;
        }
        [data-testid="stAppViewContainer"] {
            background: var(--adip-bg);
            color: var(--adip-text);
        }
        [data-testid="stHeader"] {
            background: rgba(11, 20, 37, .96);
            border-bottom: 1px solid #203650;
        }
        [data-testid="stSidebar"] {
            background: #111f34;
            border-right: 1px solid #263d5a;
            min-width: 248px;
        }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1680px;
            padding: 0.55rem 1.25rem 2rem;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 0.55rem;
        }
        [data-testid="stToolbar"] { visibility: hidden; }
        footer { visibility: hidden; }
        #MainMenu { visibility: hidden; }
        h1, h2, h3, h4, p, span, label {
            color: var(--adip-text);
        }
        h1 { font-size: 1.72rem !important; letter-spacing: -0.02em; }
        h2 { font-size: 1.32rem !important; }
        h3 { font-size: 1.08rem !important; }
        .stCaption, [data-testid="stCaptionContainer"] {
            color: var(--adip-muted) !important;
        }
        [data-testid="stMetric"] {
            background: var(--adip-panel-soft);
            border: 1px solid #294563;
            border-radius: 9px;
            padding: .8rem 1rem;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
            color: #91a8c4 !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
            color: #35d4c0 !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #294563;
            border-radius: 8px;
            overflow: hidden;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stNumberInput"] input {
            background: #0f1d30;
            color: var(--adip-text);
            border-color: #294563;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: var(--adip-teal);
            border-bottom-color: #24cdb8;
        }
        [data-testid="stExpander"] {
            background: var(--adip-panel);
            border: 1px solid #294563;
            border-radius: 8px;
        }
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
            background: #0f1d30;
            border-color: #294563;
        }
        div.stButton > button {
            border-color: #294563;
            background: #152840;
            color: #dce7f5;
            border-radius: 7px;
        }
        div.stButton > button[kind="primary"] {
            background: #24cdb8;
            color: #071727;
            border: 0;
        }
        [data-testid="stFileUploader"] section {
            background: #12243a;
            border: 1px dashed #4a6687;
            border-radius: 10px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 7px;
            margin: 1px 0;
            padding: 7px 8px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #182f49;
            border-left: 3px solid #35d4c0;
        }
        .adip-workbench-bar {
            display: flex;
            align-items: center;
            min-height: 58px;
            padding: 0.2rem 0.15rem 0.75rem;
            border-bottom: 1px solid #203650;
            margin-bottom: 0.35rem;
        }
        .adip-workbench-title {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.02rem;
            font-weight: 680;
            color: #e7eefb;
        }
        .adip-workbench-mark {
            color: #35d4c0;
            font-size: 1.15rem;
        }
        .adip-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 0.15rem 0 0.8rem;
            color: #e7eefb;
            font-size: 0.98rem;
            font-weight: 720;
        }
        .adip-sidebar-brand span {
            color: #35d4c0;
        }
        .adip-nav-group {
            color: #91a8c4;
            font-size: 0.69rem;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            margin: 0.9rem 0 0.25rem;
        }
        .adip-panel-card {
            background: #12243a;
            border: 1px solid #294563;
            border-radius: 9px;
            padding: 1rem;
        }
        @media (max-width: 900px) {
            [data-testid="stSidebar"] { min-width: 220px; }
            [data-testid="stAppViewContainer"] .main .block-container {
                padding-left: 0.6rem;
                padding-right: 0.6rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_theme() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1680px;
            padding-top: 1.25rem;
        }
        .dataset-health-ribbon {
            position: sticky;
            top: 0;
            z-index: 1000;
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.65rem;
            padding: 0.75rem;
            margin: 0.25rem 0 1.25rem;
            background: rgba(18, 36, 58, 0.96);
            border: 1px solid #294563;
            border-radius: 0.75rem;
            backdrop-filter: blur(12px);
        }
        .dataset-health-kpi {
            min-width: 0;
            padding: 0.35rem 0.6rem;
            border-left: 2px solid #24cdb8;
        }
        .dataset-health-kpi span {
            display: block;
            color: #91a8c4;
            font-size: 0.78rem;
        }
        .dataset-health-kpi strong {
            display: block;
            color: #e7eefb;
            font-size: 1.15rem;
            font-weight: 650;
            white-space: nowrap;
        }
        .severity-ribbon {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.75rem 0;
        }
        .severity-card {
            padding: 0.65rem 0.8rem;
            color: #e7eefb;
            background: #152840;
            border: 1px solid #294563;
            border-top: 3px solid #24cdb8;
            border-radius: 0.55rem;
        }
        .severity-card span {
            display: block;
            color: #91a8c4;
            font-size: 0.8rem;
        }
        .severity-card strong {
            font-size: 1.3rem;
        }
        @media (max-width: 800px) {
            .dataset-health-ribbon { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .severity-ribbon { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        [data-testid="stMetric"] {
            background: #152840;
            border: 1px solid #294563;
            border-radius: 9px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * {
            color: #91a8c4 !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            color: #35d4c0 !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #294563;
            border-radius: 8px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #263d5a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def is_categorical_dtype(dtype) -> bool:
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def stable_column_names(columns) -> list[str]:
    labels = [str(name) for name in columns]
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    reserved = set(labels)
    used = set()
    result = []
    for position, label in enumerate(labels):
        candidate = label if counts[label] == 1 else f"{label} [column {position + 1}]"
        base = candidate
        suffix = 2
        while candidate in used or (
            counts[label] > 1
            and candidate in reserved
            and counts.get(candidate, 0) == 1
        ):
            candidate = f"{base} ({suffix})"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def read_csv_bytes(file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    if file_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encodings = ["utf-32", "utf-16", "utf-8-sig", "cp1252", "latin-1"]
    elif file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16", "utf-8-sig", "cp1252", "latin-1"]
    elif b"\x00" in file_bytes[:4096]:
        encodings = ["utf-16", "utf-8-sig", "cp1252", "latin-1"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]

    decode_errors = []
    parse_errors = []
    for encoding in encodings:
        try:
            return pd.read_csv(BytesIO(file_bytes), encoding=encoding), encoding
        except UnicodeDecodeError as error:
            decode_errors.append(f"{encoding}: {error}")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
            parse_errors.append(f"{encoding}: {error}")

    if decode_errors and not parse_errors:
        raise UnicodeError(
            "The CSV encoding could not be identified. Tried "
            + ", ".join(encodings)
            + ". Re-export the file as UTF-8 or UTF-16 CSV."
        )
    if parse_errors:
        raise ValueError(
            "The file could not be parsed as a CSV using the detected encoding "
            f"options. Details: {parse_errors[-1]}"
        )
    raise ValueError("The uploaded file could not be read as a CSV.")


def parse_datetime_sample(series: pd.Series, column_name: str = "") -> bool:
    sample = series.dropna()
    if sample.empty:
        return False
    if len(sample) > 100:
        positions = np.linspace(0, len(sample) - 1, num=100, dtype=int)
        sample = sample.iloc[positions]
    try:
        parsed = parse_analysis_dates(sample, column_name)
    except (TypeError, ValueError, OverflowError):
        return False
    return len(parsed) > 0 and parsed.notna().mean() >= 0.8


def quick_cleaning_script(trim_columns: list[str], remove_duplicates: bool) -> str:
    columns_literal = json.dumps(trim_columns, ensure_ascii=False)
    duplicate_action = "cleaned = cleaned.drop_duplicates()" if remove_duplicates else ""
    return f'''import pandas as pd

source_path = "input.csv"
output_path = "cleaned_data.csv"
trim_columns = {columns_literal}

cleaned = pd.read_csv(source_path)
for column in trim_columns:
    cleaned[column] = cleaned[column].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
{duplicate_action}
cleaned.to_csv(output_path, index=False)
print(f"Saved {{len(cleaned):,}} rows to {{output_path}}")
'''


def numeric_sparkline(values: list[int]) -> str:
    if not values or max(values) == 0:
        return ""
    glyphs = "▁▂▃▄▅▆▇█"
    maximum = max(values)
    return "".join(
        glyphs[min(len(glyphs) - 1, round(value / maximum * (len(glyphs) - 1)))]
        for value in values
    )


def cramers_v(left: pd.Series, right: pd.Series) -> float | None:
    paired = pd.DataFrame({"left": left, "right": right}).dropna()
    if paired.empty:
        return None
    paired["left"] = limit_categories(paired["left"])
    paired["right"] = limit_categories(paired["right"])
    table = pd.crosstab(paired["left"], paired["right"])
    if min(table.shape) < 2:
        return None
    observed = table.to_numpy(dtype=float)
    total = observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    valid = expected > 0
    chi_squared = float((((observed - expected) ** 2) / np.where(valid, expected, 1)).sum())
    denominator = total * min(table.shape[0] - 1, table.shape[1] - 1)
    return float(np.sqrt(chi_squared / denominator)) if denominator > 0 else None


def limit_categories(series: pd.Series, limit: int = 50) -> pd.Series:
    values = series.astype("object")
    top_values = values.value_counts(dropna=True).head(limit).index
    return values.where(values.isna() | values.isin(top_values), "Other")


def numeric_category_summary(category: pd.Series, numeric: pd.Series):
    paired = pd.DataFrame({"category": category, "numeric": numeric})
    paired["category"] = limit_categories(paired["category"])
    paired["numeric"] = pd.to_numeric(paired["numeric"], errors="coerce")
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
    if paired.empty:
        return None, pd.DataFrame()
    summary = paired.groupby("category", observed=True)["numeric"].agg(
        ["count", "mean", "median", "std"]
    ).reset_index()
    overall_mean = paired["numeric"].mean()
    total_sum_squares = ((paired["numeric"] - overall_mean) ** 2).sum()
    if total_sum_squares == 0:
        eta_squared = 0.0
    else:
        group_means = paired.groupby("category", observed=True)["numeric"].mean()
        group_sizes = paired.groupby("category", observed=True)["numeric"].size()
        between_sum_squares = (
            group_sizes * (group_means - overall_mean) ** 2
        ).sum()
        eta_squared = float(between_sum_squares / total_sum_squares)
    return eta_squared, summary


def likely_sensitive_column(name: str, series: pd.Series) -> bool:
    if re.search(
        r"(^|[_\s-])(email|phone|mobile|ssn|passport|address|"
        r"birth|dob|first_name|last_name|full_name|account|customer_id|"
        r"client_id|patient_id|member_id)($|[_\s-])",
        name,
        flags=re.IGNORECASE,
    ):
        return True
    sample = series.dropna().astype(str).head(500)
    if sample.empty:
        return False
    email_matches = sample.str.contains(
        r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        regex=True,
        case=False,
    ).mean()
    phone_matches = sample.str.contains(
        r"^(?:\+?\d{10,15}|\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4})$",
        regex=True,
    ).mean()
    return bool(email_matches >= 0.5 or phone_matches >= 0.5)


def profile_for_model(profile: dict, sensitive_columns: set[str]) -> dict:
    def redact(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key in sensitive_columns:
                    continue
                if isinstance(item, dict) and "column_1" in item and "column_2" in item:
                    if item["column_1"] in sensitive_columns or item["column_2"] in sensitive_columns:
                        continue
                if isinstance(item, dict) and item.get("column") in sensitive_columns:
                    continue
                result[key] = redact(item)
            return result
        if isinstance(value, list):
            return [
                redact(item)
                for item in value
                if not (
                    isinstance(item, str) and item in sensitive_columns
                )
                and not (
                    isinstance(item, dict)
                    and (
                        item.get("column") in sensitive_columns
                        or item.get("column_1") in sensitive_columns
                        or item.get("column_2") in sensitive_columns
                    )
                )
            ]
        return value

    safe_profile = redact(profile)
    safe_profile["user_context"] = {
        "sensitive_columns_excluded": len(sensitive_columns),
        "column_descriptions": {
            name: entry.get("description", "")
            for name, entry in st.session_state.get("column_dictionary", {}).items()
            if entry.get("description") and name not in sensitive_columns
        },
        "column_units": {
            name: entry.get("unit", "")
            for name, entry in st.session_state.get("column_dictionary", {}).items()
            if entry.get("unit") and name not in sensitive_columns
        },
    }
    return safe_profile


def selected_sensitive_columns() -> set[str]:
    return {
        name
        for name, entry in st.session_state.get("column_dictionary", {}).items()
        if entry.get("sensitive")
    }


def render_analysis_chat(profile: dict, business_context: str = "") -> None:
    st.subheader("Discuss the findings")
    st.write(
        "Ask follow-up questions about the data, business implications, or next "
        "checks. Answers use the sanitized profile, not raw dataset rows."
    )
    sensitive_columns = selected_sensitive_columns()
    if sensitive_columns:
        st.caption(
            f"{len(sensitive_columns)} sensitive column(s) are excluded from the "
            "profile sent to the model."
        )
    st.caption("Avoid including personal or sensitive data in your questions.")
    privacy_signature = (
        st.session_state.get("dataset_signature"),
        tuple(sorted(sensitive_columns)),
        business_context.strip(),
    )
    if st.session_state.get("analysis_chat_privacy_signature") != privacy_signature:
        st.session_state["analysis_chat_history"] = []
        st.session_state["analysis_chat_privacy_signature"] = privacy_signature
    chat_history = st.session_state.setdefault("analysis_chat_history", [])
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about a finding, business meaning, or next step...",
        key="analysis_chat_input",
    )
    if not question:
        return

    history_for_request = chat_history[-12:]
    try:
        with st.spinner("Reading the profile and preparing an answer..."):
            result = post_json(
                "/analysis-chat",
                {
                    "profile": profile_for_model(profile, sensitive_columns),
                    "question": question.strip(),
                    "history": history_for_request,
                    "business_context": business_context.strip(),
                },
            )
        answer = result.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("The model returned an empty answer.")
        chat_history.extend([
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer},
        ])
        st.session_state["analysis_chat_history"] = chat_history
        st.rerun()
    except requests.RequestException as error:
        st.error(f"Could not get an answer from the analysis assistant: {error}")
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Could not read the analysis assistant response: {error}")


def request_analysis_investigations(profile: dict) -> dict:
    safe_profile = profile_for_model(profile, selected_sensitive_columns())
    response = post_json(
        "/analysis-investigations",
        {"profile": safe_profile},
        timeout=(5, 300),
    )
    investigations = response.get("investigations")
    if response.get("status") != "complete" or not isinstance(investigations, list):
        raise ValueError("The assistant returned an invalid investigation report.")
    return response


def request_post_analysis_diagnostics(
    profile: dict,
    business_context: str,
) -> dict:
    response = post_json(
        "/post-analysis-diagnostics",
        {
            "profile": profile_for_model(profile, selected_sensitive_columns()),
            "business_context": business_context,
        },
        timeout=(5, 300),
    )
    expected_lists = (
        "findings",
        "recommended_next_steps",
        "questions_to_validate",
        "limitations",
    )
    if (
        response.get("status") != "complete"
        or not isinstance(response.get("executive_summary"), str)
        or not response["executive_summary"].strip()
        or any(not isinstance(response.get(field), list) for field in expected_lists)
    ):
        raise ValueError("The assistant returned an invalid diagnostic report.")
    return response


def request_dynamic_analysis(findings: list[dict], business_context: str) -> dict:
    response = post_json(
        "/dynamic-analysis",
        {
            "findings": findings,
            "business_context": business_context,
        },
        timeout=(5, 300),
    )
    expected_response_fields = {
        "status",
        "executive_summary",
        "findings",
        "recommended_next_steps",
        "questions_to_validate",
        "limitations",
        "follow_up_analyses",
    }
    if (
        not isinstance(response, dict)
        or set(response) != expected_response_fields
        or response.get("status") != "complete"
    ):
        raise ValueError("The assistant returned an invalid dynamic analysis report.")

    def validate_text(value: object, field: str, maximum: int = 2000) -> None:
        if not isinstance(value, str) or not value.strip() or len(value) > maximum:
            raise ValueError(f"The assistant returned invalid {field} text.")

    def validate_text_list(
        value: object,
        field: str,
        maximum_items: int,
    ) -> None:
        if (
            not isinstance(value, list)
            or not 1 <= len(value) <= maximum_items
            or any(
                not isinstance(item, str) or not item.strip() or len(item) > 1000
                for item in value
            )
        ):
            raise ValueError(f"The assistant returned an invalid {field} list.")

    validate_text(response.get("executive_summary"), "executive_summary", 3000)
    report_findings = response.get("findings")
    if not isinstance(report_findings, list) or len(report_findings) > 8:
        raise ValueError("The assistant returned an invalid findings list.")
    finding_fields = {
        "priority",
        "title",
        "evidence",
        "data_interpretation",
        "business_interpretation",
        "validation_question",
    }
    findings_by_id = {
        item.get("id"): item
        for item in findings
        if isinstance(item, dict)
    }
    allowed_finding_ids = set(findings_by_id)
    for item in report_findings:
        if not isinstance(item, dict) or set(item) != finding_fields:
            raise ValueError("The assistant returned an invalid finding.")
        if item.get("priority") not in {"High", "Medium", "Low"}:
            raise ValueError("The assistant returned an invalid finding priority.")
        for field in finding_fields - {"priority"}:
            validate_text(item.get(field), f"finding.{field}")

    steps = response.get("recommended_next_steps")
    step_fields = {"priority", "action", "reason"}
    if not isinstance(steps, list) or len(steps) > 5:
        raise ValueError("The assistant returned an invalid recommended steps list.")
    for item in steps:
        if not isinstance(item, dict) or set(item) != step_fields:
            raise ValueError("The assistant returned an invalid recommended step.")
        if item.get("priority") not in {"High", "Medium", "Low"}:
            raise ValueError("The assistant returned an invalid step priority.")
        validate_text(item.get("action"), "step.action")
        validate_text(item.get("reason"), "step.reason")

    validate_text_list(response.get("questions_to_validate"), "questions", 6)
    validate_text_list(response.get("limitations"), "limitations", 6)

    follow_ups = response.get("follow_up_analyses")
    follow_up_fields = {
        "title",
        "analysis_type",
        "based_on_findings",
        "question",
        "approach",
        "columns",
        "expected_insight",
    }
    if not isinstance(follow_ups, list) or len(follow_ups) > 5:
        raise ValueError("The assistant returned an invalid follow-up analyses list.")
    for item in follow_ups:
        if not isinstance(item, dict) or set(item) != follow_up_fields:
            raise ValueError("The assistant returned an invalid follow-up analysis.")
        for field in ("title", "question", "approach", "expected_insight"):
            validate_text(item.get(field), f"follow_up_analysis.{field}", 800)
        analysis_type = item.get("analysis_type")
        if not isinstance(analysis_type, str):
            raise ValueError("The assistant returned an unsupported analysis type.")
        column_limits = {
            "target_screening": (1, 1),
            "conditional_relationships": (1, 1),
            "numeric_association": (2, 2),
            "multivariate_anomaly_screening": (2, 8),
        }.get(analysis_type)
        if column_limits is None:
            raise ValueError("The assistant returned an unsupported analysis type.")
        for field, minimum, maximum in (
            ("based_on_findings", 1, 4),
            ("columns", column_limits[0], column_limits[1]),
        ):
            values = item.get(field)
            if (
                not isinstance(values, list)
                or not minimum <= len(values) <= maximum
                or any(not isinstance(value, str) or not value for value in values)
                or (
                    field == "based_on_findings"
                    and any(value not in allowed_finding_ids for value in values)
                )
                or (
                    field == "columns"
                    and any(
                        value not in {
                            column
                            for identity in item["based_on_findings"]
                            for column in findings_by_id[identity]["columns"]
                        }
                        for value in values
                    )
                )
            ):
                raise ValueError(
                    f"The assistant returned an invalid follow-up {field} list."
                )
    return response


def render_profile_ai_brief(profile: dict, business_context: str) -> None:
    st.subheader("Profile-specific AI analysis")
    st.write(
        "Generate evidence-linked findings, conditional business interpretations, "
        "and recommended checks from this dataset's sanitized profile."
    )
    signature = (
        st.session_state.get("dataset_signature"),
        business_context.strip(),
        tuple(sorted(selected_sensitive_columns())),
    )
    if st.button(
        "Generate profile-specific analysis",
        key="generate_profile_ai_brief",
        type="primary",
    ):
        try:
            with st.spinner("Connecting profile findings to your context..."):
                report = request_post_analysis_diagnostics(
                    profile,
                    business_context.strip(),
                )
            st.session_state["profile_ai_brief"] = report
            st.session_state["profile_ai_brief_signature"] = signature
            st.session_state.pop("profile_ai_brief_error", None)
        except requests.Timeout:
            st.session_state["profile_ai_brief_error"] = (
                "The AI analysis timed out. Your profile is unchanged; retry when "
                "the model service is available."
            )
        except requests.RequestException as error:
            st.session_state["profile_ai_brief_error"] = (
                f"Could not generate the AI analysis: {error}"
            )
        except (KeyError, TypeError, ValueError) as error:
            st.session_state["profile_ai_brief_error"] = (
                f"Could not read the AI analysis: {error}"
            )

    error = st.session_state.get("profile_ai_brief_error")
    if error:
        st.error(error)
    report = st.session_state.get("profile_ai_brief")
    if (
        not isinstance(report, dict)
        or st.session_state.get("profile_ai_brief_signature") != signature
    ):
        return
    st.info(report["executive_summary"])
    for finding in report["findings"]:
        with st.expander(
            f"{finding['priority']} review priority · {finding['title']}",
            expanded=False,
        ):
            st.markdown(f"**Profile evidence:** {finding['evidence']}")
            st.markdown(f"**Data interpretation:** {finding['data_interpretation']}")
            st.markdown(
                f"**Possible business meaning:** {finding['business_interpretation']}"
            )
            st.markdown(f"**Question to validate:** {finding['validation_question']}")
    st.markdown("**Recommended next checks**")
    for step in report["recommended_next_steps"]:
        st.markdown(f"- **{step['action']}** — {step['reason']}")
    if report["questions_to_validate"]:
        st.markdown("**Questions to validate**")
        for question in report["questions_to_validate"]:
            st.markdown(f"- {question}")
    if report["limitations"]:
        st.caption("Limitations: " + " ".join(report["limitations"]))


def render_dynamic_analysis(
    profile: dict,
    dataset: pd.DataFrame,
    business_context: str,
) -> None:
    sensitive_columns = selected_sensitive_columns()
    automatically_detected_sensitive = {
        str(dataset.columns[position])
        for position in range(len(dataset.columns))
        if likely_sensitive_column(
            str(dataset.columns[position]),
            dataset.iloc[:, position],
        )
    }
    excluded_columns = sensitive_columns | automatically_detected_sensitive
    dataset_signature = st.session_state.get("dataset_signature")
    result_scope = (
        dataset_signature,
        tuple(sorted(excluded_columns)),
    )
    if st.session_state.get("dynamic_analysis_results_scope") != result_scope:
        st.session_state["dynamic_analysis_results"] = {}
        st.session_state["dynamic_analysis_results_scope"] = result_scope
        st.session_state["dynamic_analysis_run_errors"] = {}

    findings = collect_analysis_findings(
        profile,
        dataset,
        st.session_state,
        excluded_columns,
    )
    base_signature = (
        dataset_signature,
        business_context.strip(),
        tuple(sorted(excluded_columns)),
    )
    signature = (
        *base_signature,
        hashlib.sha256(
            json.dumps(
                findings,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    )

    def report_has_executable_follow_ups(report: object) -> bool:
        if not isinstance(report, dict):
            return False
        follow_ups = report.get("follow_up_analyses")
        if not isinstance(follow_ups, list):
            return False
        required_fields = {
            "title",
            "analysis_type",
            "based_on_findings",
            "question",
            "approach",
            "columns",
            "expected_insight",
        }
        supported_types = {
            "target_screening",
            "conditional_relationships",
            "numeric_association",
            "multivariate_anomaly_screening",
        }
        return all(
            isinstance(item, dict)
            and set(item) == required_fields
            and isinstance(item.get("analysis_type"), str)
            and item.get("analysis_type") in supported_types
            for item in follow_ups
        )

    st.write(
        "This final step gathers aggregate findings from the profile and analyses "
        "completed in this session. ADIP can identify connections and propose "
        "supported analyses that you can run locally; it will not receive raw rows "
        "or category examples."
    )
    metrics = st.columns(3)
    metrics[0].metric("Findings collected", f"{len(findings):,}")
    metrics[1].metric(
        "Analysis sources",
        f"{len({item['source'] for item in findings}):,}",
    )
    metrics[2].metric("Sensitive fields excluded", f"{len(excluded_columns):,}")

    findings_frame = pd.DataFrame([
        {
            "Source": item["source"],
            "Finding": item["finding"],
            "Columns": ", ".join(item["columns"]) or "Dataset-level",
            "Evidence": json.dumps(
                item["evidence"],
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            ),
            "Suggested next check": item["suggested_next_check"],
        }
        for item in findings
    ])
    st.dataframe(
        findings_frame,
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Column examples and row-level records are excluded. Explicitly marked "
        "sensitive fields and detected email/phone fields are omitted from findings. "
        "The model request is capped at the 100 highest-interesting findings. "
        "Suggested analyses run locally from a fixed, validated menu."
    )

    existing_report = st.session_state.get("dynamic_analysis_report")
    previous_report_signature = st.session_state.get(
        "dynamic_analysis_report_signature"
    )
    report_base_matches = (
        isinstance(existing_report, dict)
        and isinstance(previous_report_signature, tuple)
        and previous_report_signature[:3] == base_signature
    )
    existing_report_is_executable = report_has_executable_follow_ups(existing_report)
    report_matches_dataset = (
        report_base_matches and existing_report_is_executable
    )
    report_matches_findings = (
        report_matches_dataset and previous_report_signature == signature
    )
    if st.button(
        "Re-synthesize with ADIP"
        if report_base_matches
        and (not existing_report_is_executable or not report_matches_findings)
        else "Synthesize findings with ADIP",
        type="primary",
        key="run_dynamic_analysis",
    ):
        try:
            with st.spinner("Looking for connections across the collected findings..."):
                report = request_dynamic_analysis(findings, business_context.strip())
            st.session_state["dynamic_analysis_report"] = report
            st.session_state["dynamic_analysis_report_signature"] = signature
            st.session_state.pop("dynamic_analysis_report_error", None)
        except requests.Timeout:
            st.session_state["dynamic_analysis_report_error"] = (
                "The dynamic analysis timed out. Your collected findings are unchanged; "
                "submit again to retry."
            )
        except requests.RequestException as error:
            st.session_state["dynamic_analysis_report_error"] = (
                f"Could not generate the dynamic analysis: {error}"
            )
        except (KeyError, TypeError, ValueError) as error:
            st.session_state["dynamic_analysis_report_error"] = (
                f"Could not read the dynamic analysis response: {error}"
            )

    error = st.session_state.get("dynamic_analysis_report_error")
    if error:
        st.error(error)
    report = st.session_state.get("dynamic_analysis_report")
    previous_report_signature = st.session_state.get(
        "dynamic_analysis_report_signature"
    )
    report_base_matches = (
        isinstance(report, dict)
        and isinstance(previous_report_signature, tuple)
        and previous_report_signature[:3] == base_signature
    )
    report_matches_dataset = (
        report_base_matches and report_has_executable_follow_ups(report)
    )
    report_matches_findings = (
        report_matches_dataset and previous_report_signature == signature
    )
    if (
        not isinstance(report, dict)
        or not report_matches_dataset
    ):
        if report_base_matches:
            st.warning(
                "This saved report predates executable follow-up analyses. "
                "Re-synthesize to refresh it."
            )
        return
    if not report_matches_findings:
        st.info(
            "New analysis results are included in the findings above. Re-synthesize "
            "to have ADIP interpret them."
        )

    st.subheader("Cross-finding analysis")
    st.info(report["executive_summary"])
    for finding in report["findings"]:
        with st.expander(
            f"{finding['priority']} · {finding['title']}",
            expanded=False,
        ):
            st.markdown(f"**Evidence:** {finding['evidence']}")
            st.markdown(f"**Interpretation:** {finding['data_interpretation']}")
            st.markdown(
                f"**Possible business meaning:** {finding['business_interpretation']}"
            )
            st.markdown(f"**Question to validate:** {finding['validation_question']}")

    st.subheader("Suggested analyses")
    follow_up_analyses = report["follow_up_analyses"]
    finding_by_id = {item["id"]: item["finding"] for item in findings}
    run_results = st.session_state.get("dynamic_analysis_results", {})
    run_errors = st.session_state.get("dynamic_analysis_run_errors", {})
    if follow_up_analyses:
        for analysis in follow_up_analyses:
            analysis_id = hashlib.sha256(
                json.dumps(
                    analysis,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:20]
            with st.expander(analysis["title"], expanded=False):
                st.markdown(f"**Question:** {analysis['question']}")
                st.markdown(f"**Approach:** {analysis['approach']}")
                st.markdown(
                    f"**Analysis type:** `{analysis['analysis_type']}`"
                )
                st.markdown(
                    "**Fields:** "
                    + (", ".join(analysis["columns"]) or "Dataset-level")
                )
                st.markdown(
                    "**Based on:** "
                    + "; ".join(
                        finding_by_id.get(identity, identity)
                        for identity in analysis["based_on_findings"]
                    )
                )
                st.caption(analysis["expected_insight"])
                completed = run_results.get(analysis_id)
                if completed is None and st.button(
                    "Run this analysis",
                    key=f"run_dynamic_follow_up_{analysis_id}",
                    type="primary",
                ):
                    try:
                        with st.spinner("Running the selected analysis locally..."):
                            completed = run_dynamic_follow_up(
                                dataset,
                                analysis,
                                analysis_id,
                                excluded_columns,
                            )
                        run_results = dict(run_results)
                        run_results[analysis_id] = completed
                        st.session_state["dynamic_analysis_results"] = run_results
                        run_errors = dict(run_errors)
                        run_errors.pop(analysis_id, None)
                        st.session_state["dynamic_analysis_run_errors"] = run_errors
                    except (
                        FloatingPointError,
                        KeyError,
                        np.linalg.LinAlgError,
                        TypeError,
                        ValueError,
                    ) as error:
                        run_errors = dict(run_errors)
                        run_errors[analysis_id] = str(error)
                        st.session_state["dynamic_analysis_run_errors"] = run_errors

                if completed is not None:
                    st.success(completed["summary"])
                    if completed["table"]:
                        st.dataframe(
                            pd.DataFrame(completed["table"]),
                            hide_index=True,
                            use_container_width=True,
                        )
                elif analysis_id in run_errors:
                    st.error(
                        "This analysis could not run: "
                        + str(run_errors[analysis_id])
                    )
                else:
                    st.caption(
                        "This analysis has not run yet. Its results will be added "
                        "to the findings for the next synthesis."
                    )
    else:
        st.info("The collected findings did not support an executable analysis.")

    st.subheader("Recommended checks")
    for step in report["recommended_next_steps"]:
        st.markdown(f"- **{step['action']}** — {step['reason']}")
    if report["questions_to_validate"]:
        st.markdown("**Questions to validate**")
        for question in report["questions_to_validate"]:
            st.markdown(f"- {question}")
    if report["limitations"]:
        st.caption("Limitations: " + " ".join(report["limitations"]))


def request_descriptive_narrative(
    summary: dict,
    business_context: str,
) -> dict:
    response = post_json(
        "/descriptive-narrative",
        {"summary": summary, "business_context": business_context},
        timeout=(5, 300),
    )
    list_fields = (
        "trends",
        "segment_drivers",
        "seasonality",
        "business_implications",
        "next_questions",
        "limitations",
    )
    if (
        response.get("status") != "complete"
        or not isinstance(response.get("executive_summary"), str)
        or not response["executive_summary"].strip()
        or any(not isinstance(response.get(field), list) for field in list_fields)
    ):
        raise ValueError("The assistant returned an invalid descriptive narrative.")
    return response


def render_analysis_investigations() -> None:
    st.subheader("Optional AI-generated investigation questions")
    st.write(
        "These are evidence-led hypotheses for you to investigate—not confirmed "
        "data defects or causal conclusions. The assistant only received the "
        "sanitized profile, not the raw dataset."
    )
    current_signature = (
        st.session_state.get("dataset_signature"),
        tuple(sorted(selected_sensitive_columns())),
    )
    has_report = (
        st.session_state.get("analysis_investigations_signature")
        == current_signature
        and "analysis_investigations" in st.session_state
    )
    if not has_report:
        error = st.session_state.get("analysis_investigations_error")
        if error:
            st.warning(f"Could not generate investigation questions: {error}")
        if st.button(
            "Generate investigation questions",
            type="primary",
            key="retry_analysis_investigations",
        ):
            try:
                with st.spinner("Reviewing the profile for investigation leads..."):
                    report = request_analysis_investigations(
                        st.session_state["profile"]
                    )
                st.session_state["analysis_investigations"] = report
                st.session_state["analysis_investigations_signature"] = current_signature
                st.session_state.pop("analysis_investigations_error", None)
                st.rerun()
            except requests.Timeout:
                message = (
                    "The model took too long to generate investigation questions. "
                    "Your profile is saved; use the button to retry."
                )
                st.session_state["analysis_investigations_error"] = message
                st.warning(message)
            except requests.RequestException as error:
                st.session_state["analysis_investigations_error"] = str(error)
                st.error(f"Could not generate investigation questions: {error}")
            except (KeyError, TypeError, ValueError) as error:
                st.session_state["analysis_investigations_error"] = str(error)
                st.error(f"Could not read investigation questions: {error}")
        return

    report = st.session_state["analysis_investigations"]
    investigations = report["investigations"]
    if not investigations:
        st.info(
            "The assistant found no specific investigation leads in this profile. "
            "Add business context or define an outcome to guide further analysis."
        )
        return

    for index, investigation in enumerate(investigations, start=1):
        priority = investigation["priority"]
        with st.expander(
            f"{priority.upper()} | {index:02d} | {investigation['title']}",
            expanded=index == 1,
        ):
            st.markdown(f"**Profile signal:** {investigation['signal']}")
            st.markdown(f"**Why investigate:** {investigation['why_it_matters']}")
            st.markdown(f"**Question:** {investigation['question']}")
            checks = investigation.get("suggested_checks", [])
            if checks:
                st.markdown("**Suggested checks**")
                for check in checks:
                    st.markdown(f"- {check}")

    if st.button("Regenerate investigation questions", key="regenerate_analysis_investigations"):
        try:
            with st.spinner("Reviewing the profile for additional investigation leads..."):
                report = request_analysis_investigations(st.session_state["profile"])
            st.session_state["analysis_investigations"] = report
            st.session_state["analysis_investigations_signature"] = current_signature
            st.session_state.pop("analysis_investigations_error", None)
            st.rerun()
        except requests.Timeout:
            st.error(
                "The model took too long to regenerate investigation questions. "
                "Your profile is unchanged; retry when the model service is available."
            )
        except requests.RequestException as error:
            st.error(f"Could not regenerate investigation questions: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not read investigation questions: {error}")


def post_json(
    endpoint: str,
    payload: dict,
    timeout: tuple[int, int] = (5, 180),
) -> dict:
    response = requests.post(
        f"{API_BASE_URL}{endpoint}",
        json=payload,
        timeout=timeout,
    )
    try:
        body = response.json()
    except ValueError:
        body = {"detail": response.text or "The API returned an invalid response."}
    if not response.ok:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        raise requests.HTTPError(
            f"API request failed ({response.status_code}): {detail}",
            response=response,
        )
    if not isinstance(body, dict):
        raise ValueError("The API response must be a JSON object.")
    return body


def validation_rule_findings(
    dataset: pd.DataFrame,
    required_columns: list[str],
    unique_key_columns: list[str],
    numeric_bounds: dict[str, dict[str, float | None]],
    allowed_values: dict[str, list[str]],
) -> list[dict]:
    row_count = len(dataset)
    findings = []

    def add_finding(
        rule: str,
        columns: str,
        invalid_rows: pd.Series,
        expectation: str,
        recommendation: str,
    ):
        invalid_rows = invalid_rows.fillna(False).astype(bool)
        count = int(invalid_rows.sum())
        if count:
            findings.append({
                "Severity": "High",
                "Rule": rule,
                "Column(s)": columns,
                "Affected rows": count,
                "Affected (%)": count * 100.0 / row_count if row_count else 0.0,
                "Example CSV rows (1-based)": [
                    int(position) + 1
                    for position in np.flatnonzero(invalid_rows.to_numpy())[:10]
                ],
                "Expectation": expectation,
                "Recommended action": recommendation,
            })

    for column in required_columns:
        add_finding(
            "Required / completeness",
            column,
            dataset[column].isna(),
            "Every row has a value",
            "Confirm the source or define an approved missing-value handling policy.",
        )

    if unique_key_columns:
        key_data = dataset[unique_key_columns]
        invalid_key_rows = key_data.isna().any(axis=1) | key_data.duplicated(keep=False)
        add_finding(
            "Unique record key",
            ", ".join(unique_key_columns),
            invalid_key_rows,
            "Key values are complete and unique",
            "Verify the intended business key; correct missing or duplicated key values.",
        )

    for column, bounds in numeric_bounds.items():
        source = dataset[column]
        values = pd.to_numeric(source, errors="coerce")
        invalid = source.notna() & (values.isna() | ~np.isfinite(values))
        if bounds["minimum"] is not None:
            invalid |= values < bounds["minimum"]
        if bounds["maximum"] is not None:
            invalid |= values > bounds["maximum"]
        configured = []
        if bounds["minimum"] is not None:
            configured.append(f">= {bounds['minimum']:g}")
        if bounds["maximum"] is not None:
            configured.append(f"<= {bounds['maximum']:g}")
        add_finding(
            "Numeric range / validity",
            column,
            invalid,
            " and ".join(configured) + "; finite numeric values",
            "Check the source values and confirm the business-approved range.",
        )

    for column, allowed in allowed_values.items():
        source = dataset[column]
        invalid = source.notna() & ~source.astype(str).isin(allowed)
        add_finding(
            "Allowed values / validity",
            column,
            invalid,
            "One of: " + ", ".join(repr(value) for value in allowed),
            "Correct unexpected values or update the approved value set.",
        )
    return findings


def render_data_quality(
    dataset: pd.DataFrame,
    column_names: list[str],
    quality: dict,
) -> None:
    st.subheader("Profile-based screening")
    st.write(
        "Deterministic checks flag patterns worth reviewing; they are not proof "
        "that a value is wrong. Severity uses documented default thresholds."
    )
    findings = quality.get("quality_findings", [])
    finding_counts = quality.get("quality_finding_counts", {})
    severity_colors = {
        "critical": "#EF4444",
        "high": "#F59E0B",
        "medium": "#3B82F6",
        "low": "#8B5CF6",
    }
    severity_cards = "".join(
        (
            '<div class="severity-card" style="border-top-color:'
            f'{severity_colors[severity]}">'
            f"<span>{severity.title()}</span>"
            f"<strong>{int(finding_counts.get(severity, 0))}</strong>"
            "</div>"
        )
        for severity in ("critical", "high", "medium", "low")
    )
    st.markdown(
        f'<div class="severity-ribbon">{severity_cards}</div>',
        unsafe_allow_html=True,
    )
    if findings:
        display_findings = pd.DataFrame(findings).rename(columns={
            "severity": "Severity",
            "dimension": "Dimension",
            "rule": "Rule",
            "column": "Column",
            "affected_count": "Affected rows",
            "affected_percentage": "Affected (%)",
            "summary": "Finding",
            "evidence": "Evidence",
            "recommendation": "Recommended action",
        })
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        display_findings["_severity_order"] = (
            display_findings["Severity"].map(severity_order).fillna(4)
        )
        display_findings["Severity"] = display_findings["Severity"].str.title()
        display_findings = display_findings.sort_values(
            ["_severity_order", "Affected rows"],
            ascending=[True, False],
            na_position="last",
            kind="stable",
        ).drop(columns="_severity_order")
        st.dataframe(
            display_findings,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Affected (%)": st.column_config.ProgressColumn(
                    "Affected (%)",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                )
            },
        )
    else:
        st.success("No findings from the available profile-based screening rules.")
    for note in quality.get("quality_assessment_notes", []):
        st.caption(note)

    st.divider()
    st.subheader("Business validation rules")
    st.write(
        "Define expected constraints for this dataset. Violations are reported as "
        "high severity; these rules should reflect your business requirements."
    )
    st.caption("Validation rules are retained for this dataset in the current Streamlit session.")
    required_columns = st.multiselect(
        "Required fields (must not be missing)",
        column_names,
        key="quality_required_columns",
    )
    unique_key_columns = st.multiselect(
        "Unique record key (complete and unique together)",
        column_names,
        key="quality_unique_key_columns",
    )

    numeric_columns = [
        column
        for column in column_names
        if pd.api.types.is_numeric_dtype(dataset[column].dtype)
        and not pd.api.types.is_bool_dtype(dataset[column].dtype)
        and not pd.api.types.is_complex_dtype(dataset[column].dtype)
    ]
    numeric_bounds = st.session_state.setdefault("quality_numeric_bounds", {})
    if numeric_columns:
        with st.expander("Add numeric range rules"):
            range_column = st.selectbox(
                "Numeric field",
                numeric_columns,
                key="quality_range_column",
            )
            lower, upper = st.columns(2)
            with lower:
                use_minimum = st.checkbox(
                    "Set minimum",
                    key=f"quality_min_enabled_{range_column}",
                )
                minimum = (
                    st.number_input(
                        "Minimum value",
                        value=0.0,
                        key=f"quality_min_value_{range_column}",
                    )
                    if use_minimum
                    else None
                )
            with upper:
                use_maximum = st.checkbox(
                    "Set maximum",
                    key=f"quality_max_enabled_{range_column}",
                )
                maximum = (
                    st.number_input(
                        "Maximum value",
                        value=0.0,
                        key=f"quality_max_value_{range_column}",
                    )
                    if use_maximum
                    else None
                )
            if st.button("Save numeric range", key="quality_save_range"):
                if minimum is None and maximum is None:
                    st.error("Set at least a minimum or maximum.")
                elif minimum is not None and maximum is not None and minimum > maximum:
                    st.error("The minimum cannot exceed the maximum.")
                else:
                    numeric_bounds[range_column] = {
                        "minimum": minimum,
                        "maximum": maximum,
                    }
                    st.session_state["quality_numeric_bounds"] = numeric_bounds
            if numeric_bounds:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Column": column,
                            "Minimum": rule["minimum"],
                            "Maximum": rule["maximum"],
                        }
                        for column, rule in numeric_bounds.items()
                    ]),
                    hide_index=True,
                    use_container_width=True,
                )
                remove_range = st.selectbox(
                    "Remove a range rule",
                    ["None"] + list(numeric_bounds),
                    key="quality_remove_range",
                )
                if remove_range != "None" and st.button(
                    "Remove selected range",
                    key="quality_remove_range_button",
                ):
                    del numeric_bounds[remove_range]
                    st.session_state["quality_numeric_bounds"] = numeric_bounds
                    st.rerun()

    categorical_columns = [
        column
        for column in column_names
        if is_categorical_dtype(dataset[column].dtype)
    ]
    allowed_values = st.session_state.setdefault("quality_allowed_values", {})
    if categorical_columns:
        with st.expander("Add allowed-value rules"):
            allowed_column = st.selectbox(
                "Categorical field",
                categorical_columns,
                key="quality_allowed_column",
            )
            allowed_text = st.text_area(
                "Allowed values (one exact value per line)",
                key=f"quality_allowed_text_{allowed_column}",
            )
            if st.button("Save allowed values", key="quality_save_allowed"):
                values = list(dict.fromkeys(
                    value
                    for value in allowed_text.splitlines()
                    if value.strip()
                ))
                if not values:
                    st.error("Enter at least one allowed value.")
                else:
                    allowed_values[allowed_column] = values
                    st.session_state["quality_allowed_values"] = allowed_values
            if allowed_values:
                st.dataframe(
                    pd.DataFrame([
                        {"Column": column, "Allowed values": ", ".join(values)}
                        for column, values in allowed_values.items()
                    ]),
                    hide_index=True,
                    use_container_width=True,
                )
                remove_allowed = st.selectbox(
                    "Remove an allowed-value rule",
                    ["None"] + list(allowed_values),
                    key="quality_remove_allowed",
                )
                if remove_allowed != "None" and st.button(
                    "Remove selected allowed-value rule",
                    key="quality_remove_allowed_button",
                ):
                    del allowed_values[remove_allowed]
                    st.session_state["quality_allowed_values"] = allowed_values
                    st.rerun()

    rule_findings = validation_rule_findings(
        dataset,
        required_columns,
        unique_key_columns,
        numeric_bounds,
        allowed_values,
    )
    st.session_state["business_validation_findings"] = [
        {
            "Rule": item["Rule"],
            "Column(s)": item["Column(s)"],
            "Affected rows": item["Affected rows"],
            "Affected (%)": item["Affected (%)"],
        }
        for item in rule_findings
    ]
    st.session_state["business_validation_signature"] = (
        st.session_state.get("dataset_signature")
    )
    st.subheader("Validation results")
    if rule_findings:
        st.warning(
            f"{len(rule_findings)} configured rule(s) currently have violations."
        )
        st.dataframe(
            pd.DataFrame(rule_findings),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "Download validation findings (CSV)",
            pd.DataFrame(rule_findings).to_csv(index=False).encode("utf-8-sig"),
            file_name="data_quality_validation.csv",
            mime="text/csv",
        )
    else:
        configured_rule_count = (
            len(required_columns)
            + bool(unique_key_columns)
            + len(numeric_bounds)
            + len(allowed_values)
        )
        if configured_rule_count:
            st.success("All configured validation rules passed.")
        else:
            st.info("Add required fields, a unique key, or value constraints to validate this dataset.")


def render_model_readiness(dataset: pd.DataFrame, column_names: list[str]) -> None:
    st.subheader("Target and validation readiness")
    st.write(
        "Review target support, class balance, identifier/leakage risks, and an "
        "appropriate validation strategy before modeling. No model is trained here."
    )
    target_column = st.selectbox(
        "Proposed target / outcome",
        column_names,
        key="readiness_target",
    )
    date_options = ["None"] + [
        column_names[position]
        for position in range(len(column_names))
        if parse_datetime_sample(
            dataset.iloc[:, position],
            column_names[position],
        )
    ]
    chosen_date = st.selectbox(
        "Optional time field for future prediction",
        date_options,
        key="readiness_date",
        help=(
            "Choose a timestamp representing when predictions would be made. "
            "Date-like features occurring after this reference time are flagged "
            "as possible temporal leakage."
        ),
    )
    group_options = ["None"] + [
        column_names[position]
        for position in range(len(column_names))
        if column_names[position] != target_column
    ]
    chosen_group = st.selectbox(
        "Optional entity field for group-based validation",
        group_options,
        key="readiness_group",
        help="Examples: customer, patient, device, store, or account identifier.",
    )
    split_strategy = st.selectbox(
        "Validation assumption",
        [
            "Random split (assume independent rows)",
            "Chronological split (predict future)",
            "Group split (keep entities together)",
        ],
        key="readiness_split_strategy",
    )
    if st.button(
        "Run model-readiness review",
        key="run_model_readiness",
        type="primary",
    ):
        try:
            report = model_readiness(
                dataset,
                target_column,
                date_column=None if chosen_date == "None" else chosen_date,
                group_column=None if chosen_group == "None" else chosen_group,
                split_strategy=split_strategy,
            )
            st.session_state["readiness_report"] = report
            st.session_state["readiness_signature"] = (
                st.session_state.get("dataset_signature"),
                target_column,
                chosen_date,
                chosen_group,
                split_strategy,
            )
        except (ValueError, TypeError) as error:
            st.error(f"Could not assess model readiness: {error}")

    signature = (
        st.session_state.get("dataset_signature"),
        target_column,
        chosen_date,
        chosen_group,
        split_strategy,
    )
    if st.session_state.get("readiness_signature") != signature:
        st.info("Choose the target and validation assumptions, then run the review.")
        return
    report = st.session_state["readiness_report"]
    metrics = st.columns(6)
    metrics[0].metric("Likely task", report["task_type"])
    metrics[1].metric("Rows", f"{report['row_count']:,}")
    metrics[2].metric("Features", f"{report['feature_count']:,}")
    metrics[3].metric("Target complete", f"{report['target_non_missing']:,}")
    metrics[4].metric("Target missing", f"{report['target_missing']:,}")
    metrics[5].metric(
        "Target non-finite",
        f"{report['target_invalid_numeric']:,}",
    )
    st.markdown(f"**Suggested validation design:** {report['validation_plan']}")
    st.caption(
        "Task classification is a heuristic: numeric outcomes with at most 20 "
        "distinct values that repeat are treated as likely classes; confirm this "
        "with the domain owner."
    )
    target_summary = report["target_summary"]
    if target_summary.get("type") == "categorical" and target_summary.get("classes"):
        st.markdown("**Target class support**")
        st.dataframe(
            pd.DataFrame(target_summary["classes"]),
            hide_index=True,
            use_container_width=True,
        )
        if target_summary["classes_omitted"]:
            st.caption(
                f"{target_summary['classes_omitted']} additional classes omitted."
            )
    elif target_summary.get("type") == "numeric":
        summary_columns = [
            ("Mean", "mean"),
            ("Median", "median"),
            ("Standard deviation", "standard_deviation"),
            ("Minimum", "minimum"),
            ("P01", "p01"),
            ("P25", "p25"),
            ("P75", "p75"),
            ("P99", "p99"),
            ("Maximum", "maximum"),
        ]
        st.markdown("**Numeric target distribution**")
        st.dataframe(
            pd.DataFrame([{
                label: target_summary[key]
                for label, key in summary_columns
            }]),
            hide_index=True,
            use_container_width=True,
        )
    if report["candidate_risks"]:
        st.markdown("**Potential identifiers or leakage candidates**")
        st.dataframe(
            pd.DataFrame(report["candidate_risks"]),
            hide_index=True,
            use_container_width=True,
        )
    if report["warnings"]:
        warnings_frame = pd.DataFrame(report["warnings"])
        st.markdown("**Readiness findings**")
        st.dataframe(
            warnings_frame,
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.success("No common readiness warnings were triggered by these checks.")
    st.warning(
        "Leakage screening uses names, identifiers, direct target copies, "
        "near-perfect single-feature held-out prediction, and (when a reference "
        "date is selected) feature timestamps after that date. These are review "
        "signals, not proof: confirm feature availability at prediction time and "
        "decide the split unit using how the system will be deployed."
    )
    if report["warnings"]:
        explain_to_user(
            f"The review found {len(report['warnings'])} point(s) to check before "
            f"building a model for {target_column}. Start with missing or unusual "
            "outcome values and any fields that may not be known when a prediction "
            "is made. These are review prompts, not a verdict that modeling will fail."
        )
    else:
        explain_to_user(
            f"The selected outcome, {target_column}, and split plan passed these "
            "basic checks. This is a useful starting point, not a guarantee that a "
            "future model will be accurate or fair."
        )


def render_multivariate_anomalies(dataset: pd.DataFrame, column_names: list[str]) -> None:
    st.subheader("Multivariate anomaly candidates")
    st.write(
        "Isolation Forest flags rows whose numeric feature combinations differ from "
        "the broader dataset. It does not determine whether a row is erroneous."
    )
    explain_to_user(
        "This looks for records that are unusual when several numeric fields are "
        "considered together. An unusual record may be a valid rare case, so check "
        "the source and business context before changing or removing it."
    )
    numeric_columns = [
        column_names[position]
        for position in range(len(column_names))
        if pd.api.types.is_numeric_dtype(dataset.iloc[:, position].dtype)
        and not pd.api.types.is_bool_dtype(dataset.iloc[:, position].dtype)
        and not pd.api.types.is_complex_dtype(dataset.iloc[:, position].dtype)
    ]
    if len(numeric_columns) < 2:
        st.info("At least two numeric columns are required for multivariate screening.")
        return
    default_features = numeric_columns[:20]
    selected_features = st.multiselect(
        "Numeric features",
        numeric_columns,
        default=default_features,
        key="anomaly_features",
        help="At most 20 selected features and 10,000 sampled rows are analyzed.",
    )
    contamination = st.slider(
        "Expected fraction to flag for review",
        min_value=0.01,
        max_value=0.20,
        value=0.02,
        step=0.01,
        key="anomaly_contamination",
        help="This is a detector setting, not an estimate of the true error rate.",
    )
    if st.button(
        "Screen for multivariate anomalies",
        key="run_anomaly_screen",
        type="primary",
    ):
        try:
            result = multivariate_anomaly_screen(
                dataset,
                selected_features,
                contamination=contamination,
            )
            st.session_state["anomaly_result"] = result
            st.session_state["anomaly_signature"] = (
                st.session_state.get("dataset_signature"),
                tuple(selected_features),
                contamination,
            )
        except (ValueError, TypeError, FloatingPointError) as error:
            st.error(f"Could not screen for multivariate anomalies: {error}")

    signature = (
        st.session_state.get("dataset_signature"),
        tuple(selected_features),
        contamination,
    )
    if st.session_state.get("anomaly_signature") != signature:
        st.info("Select numeric features and run the anomaly screen.")
        return
    result = st.session_state["anomaly_result"]
    if result["status"] != "complete":
        st.info(result["status"])
        return
    metrics = st.columns(4)
    metrics[0].metric("Rows scored", f"{result['scored_rows']:,}")
    metrics[1].metric("Flagged candidates", f"{result['anomaly_count']:,}")
    metrics[2].metric("Features used", result["feature_count"])
    metrics[3].metric("Contamination setting", f"{result['contamination']:.1%}")
    st.caption(result["score_note"])
    if result["sampled"]:
        st.warning(
            "A deterministic sample of up to 10,000 eligible rows was scored. "
            "Unscored rows are not assessed."
        )
    anomalies = result["anomalies"]
    if anomalies.empty:
        st.success("No rows were flagged at the selected detector setting.")
    else:
        st.dataframe(anomalies, hide_index=True, use_container_width=True)
        st.download_button(
            "Download anomaly candidates (CSV)",
            anomalies.to_csv(index=False).encode("utf-8-sig"),
            file_name="multivariate_anomaly_candidates.csv",
            mime="text/csv",
        )
    st.caption(
        "Numeric missing values are median-imputed and features are robust-scaled. "
        "Treat flags as investigation candidates; review source systems, valid edge "
        "cases, and domain constraints before taking action."
    )
    if result["anomaly_count"]:
        explain_to_user(
            f"{result['anomaly_count']:,} of the scored records look unusual compared "
            "with the selected numeric fields. Review those rows for recording "
            "problems, rare-but-valid situations, or meaningful special cases; the "
            "flag alone cannot tell which explanation is correct."
        )
    else:
        explain_to_user(
            "No rows stood out at the chosen detector setting. This does not rule "
            "out data issues; it only means this screen did not flag a record."
        )


def render_representativeness(dataset: pd.DataFrame, column_names: list[str]) -> None:
    st.subheader("Cohort coverage and distribution shift")
    st.write(
        "Compare two observed groups to see whether feature distributions or "
        "missingness differ. This is not a population-representativeness score."
    )
    explain_to_user(
        "Choose two groups to see where their data differs. A difference can point "
        "to a question worth investigating, but this comparison cannot say which "
        "group is correct or whether either group represents people outside this file."
    )
    categorical_columns = [
        column_names[position]
        for position in range(len(column_names))
        if is_categorical_dtype(dataset.iloc[:, position].dtype)
    ]
    if not categorical_columns:
        st.info(
            "No categorical columns are available to define cohorts. Add or identify "
            "a segment, region, source, or other grouping field."
        )
        return
    group_column = st.selectbox(
        "Cohort / segment column",
        categorical_columns,
        key="cohort_group_column",
    )
    group_values = (
        dataset[group_column].dropna().astype(str).value_counts().index.tolist()
    )
    if len(group_values) < 2:
        st.info("The selected cohort field needs at least two observed groups.")
        return
    group_values_omitted = max(0, len(group_values) - 50)
    group_values = group_values[:50]
    if group_values_omitted:
        st.caption(
            f"Showing the 50 most frequent cohort values; "
            f"{group_values_omitted:,} additional values are omitted."
        )
    select_a, select_b = st.columns(2)
    with select_a:
        group_a = st.selectbox(
            "Reference cohort A",
            group_values,
            key="cohort_group_a",
        )
    group_b_options = [value for value in group_values if value != group_a]
    with select_b:
        group_b = st.selectbox(
            "Comparison cohort B",
            group_b_options,
            key="cohort_group_b",
        )
    st.caption(
        "The reference group is only a comparison anchor; it is not assumed to "
        "represent the intended population."
    )
    if st.button(
        "Compare cohort coverage",
        key="run_cohort_comparison",
        type="primary",
    ):
        try:
            result = cohort_comparison(dataset, group_column, group_a, group_b)
            st.session_state["cohort_result"] = result
            st.session_state["cohort_signature"] = (
                st.session_state.get("dataset_signature"),
                group_column,
                group_a,
                group_b,
            )
        except (ValueError, TypeError) as error:
            st.error(f"Could not compare cohorts: {error}")

    signature = (
        st.session_state.get("dataset_signature"),
        group_column,
        group_a,
        group_b,
    )
    if st.session_state.get("cohort_signature") != signature:
        st.info("Choose two cohort values and run the comparison.")
        return
    result = st.session_state["cohort_result"]
    metrics = st.columns(2)
    metrics[0].metric(
        f"{group_a} rows",
        f"{result['group_a_rows']:,}"
        + (" (sampled)" if result["group_a_sampled"] else ""),
    )
    metrics[1].metric(
        f"{group_b} rows",
        f"{result['group_b_rows']:,}"
        + (" (sampled)" if result["group_b_sampled"] else ""),
    )
    comparisons = result["comparisons"]
    if comparisons.empty:
        st.info("No other feature columns are available to compare.")
    else:
        comparisons["_shift_abs"] = pd.to_numeric(
            comparisons["Shift"], errors="coerce"
        ).abs()
        comparisons = comparisons.sort_values(
            ["_shift_abs", "Missingness gap (pp)"],
            ascending=[False, False],
            na_position="last",
        ).drop(columns="_shift_abs")
        st.dataframe(comparisons, hide_index=True, use_container_width=True)
        st.download_button(
            "Download cohort comparison (CSV)",
            comparisons.to_csv(index=False).encode("utf-8-sig"),
            file_name="cohort_coverage_and_shift.csv",
            mime="text/csv",
        )
    st.warning(result["warning"])
    if result["group_a_sampled"] or result["group_b_sampled"]:
        st.caption(
            "A deterministic sample of up to 5,000 rows per selected cohort was used."
        )
    if not comparisons.empty:
        largest_shift = comparisons.iloc[0]
        explain_to_user(
            f"Among the compared fields, {largest_shift['Feature']} shows the largest "
            f"distribution difference between {group_a} and {group_b} "
            f"(reported shift {largest_shift['Shift']}). Check whether the groups "
            "were collected in different ways or represent genuinely different "
            "situations. A shift is not automatically a problem."
        )
    else:
        explain_to_user(
            "The selected groups do not have other fields available to compare. "
            "Try a different grouping column or add more detail to the dataset."
        )


def render_profile(
    profile: dict,
    dataset: pd.DataFrame,
    show_sidebar_chat: bool = True,
    analysis_view: int | None = None,
) -> None:
    metadata = profile.get("metadata", {})
    quality = profile.get("data_quality", {})
    column_names = metadata.get("column_names", [str(name) for name in dataset.columns])
    dataset = dataset.copy()
    dataset.columns = column_names
    missing_share = (
        float(dataset.isna().mean().mean() * 100)
        if dataset.shape[0] and dataset.shape[1]
        else 0.0
    )
    duplicate_count = int(dataset.duplicated().sum())
    readiness_score = data_readiness_score(dataset)
    kpis = (
        ("Rows", f"{len(dataset):,}"),
        ("Columns", f"{len(column_names):,}"),
        ("Missingness", f"{missing_share:.1f}%"),
        ("Duplicates", f"{duplicate_count:,}"),
        ("Data readiness", f"{readiness_score}/100"),
    )
    ribbon_items = "".join(
        (
            '<div class="dataset-health-kpi">'
            f"<span>{label}</span><strong>{value}</strong></div>"
        )
        for label, value in kpis
    )
    st.markdown(
        f'<div class="dataset-health-ribbon" role="status" '
        f'aria-label="Dataset health summary">{ribbon_items}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Data readiness is a quality heuristic based on missingness, exact "
        "duplicates, and non-finite numeric values; it is not a model score."
    )
    inferred_currency_columns = st.session_state.get(
        "currency_inferred_columns",
        [],
    )
    inferred_year_columns = st.session_state.get("year_inferred_columns", [])
    if inferred_currency_columns or inferred_year_columns:
        inferred_descriptions = []
        if inferred_year_columns:
            inferred_descriptions.append(
                "calendar-year fields: " + ", ".join(inferred_year_columns)
            )
        if inferred_currency_columns:
            inferred_descriptions.append(
                "currency-like numeric fields: " + ", ".join(inferred_currency_columns)
            )
        st.info(
            "Schema inference identified "
            + "; ".join(inferred_descriptions)
            + ". Confirm these types in Data Preview & Schema."
        )

    if analysis_view is None:
        overview_tab, features_tab, relationship_tab, coach_tab = st.tabs(
            [
                "Overview & Health",
                "Distributions & Features",
                "Relationships & Anomalies",
                "AI Coach & Model Export",
            ]
        )
        dataset_specific_tab = quality_tab = tab1 = meaning_tab = overview_tab
        hygiene_tab = quality_tab
        tab2 = tab3 = tab4 = features_tab
        correlation_tab = tab4
        statistical_tab = tab5 = anomaly_tab = tab6 = cohort_tab = relationship_tab
        conditional_tab = statistical_tab
        readiness_tab = tab7 = coach_tab
        brief_tab = tab7
    else:
        section_tabs = st.tabs(
            [
                "Dataset-specific analysis",
                "Preview & schema",
                "Meaning of columns",
                "Quality & validation",
                "Hygiene quick fixes",
                "Numeric diagnostics",
                "Categorical features",
                "Missingness & dynamics",
                "Correlation",
                "Target screening",
                "Conditional relationships",
                "Bivariate explorer",
                "Time & target",
                "Anomalies",
                "Cohort comparison",
                "Model readiness",
                "Context & privacy",
                "Dynamic analysis",
            ]
        )
        (
            dataset_specific_tab,
            tab1,
            meaning_tab,
            quality_tab,
            hygiene_tab,
            tab2,
            tab3,
            tab4,
            correlation_tab,
            statistical_tab,
            conditional_tab,
            tab5,
            tab6,
            anomaly_tab,
            cohort_tab,
            readiness_tab,
            tab7,
            brief_tab,
        ) = section_tabs

    with dataset_specific_tab:
        st.markdown('<div id="analysis-specific"></div>', unsafe_allow_html=True)
        st.header("Dataset-Specific Analysis")
        st.write(
            "These suggestions are based on the uploaded dataset's schema and "
            "observed patterns. They point to analyses already available below; "
            "they do not infer your business goal or establish causality."
        )
        try:
            recommendation_report = build_analysis_recommendations(dataset)
        except (TypeError, ValueError, OverflowError) as error:
            st.error(f"Could not inspect this dataset for tailored analyses: {error}")
        else:
            st.info(recommendation_report["summary"])
            for index, recommendation in enumerate(
                recommendation_report["recommendations"],
                start=1,
            ):
                destination_group = (
                    "Overview & Health"
                    if recommendation["section"] in {
                        "analysis-specific",
                        "analysis-quality",
                        "analysis-preview",
                    }
                    else "Distributions & Features"
                    if recommendation["section"] in {
                        "analysis-numeric",
                        "analysis-categorical",
                        "analysis-missingness",
                    }
                    else "AI Coach & Model Export"
                    if recommendation["section"] in {
                        "analysis-readiness",
                        "analysis-privacy",
                    }
                    else "Relationships & Anomalies"
                )
                with st.expander(
                    f"{recommendation['priority']} · {recommendation['title']}",
                    expanded=index <= 2,
                ):
                    st.markdown(f"**Dataset signal:** {recommendation['evidence']}")
                    st.markdown(f"**Why this may help:** {recommendation['why']}")
                    st.caption(f"Explore this in **{destination_group}**.")
            signals = recommendation_report["signals"]
            if signals.get("candidate_outcomes"):
                st.caption(
                    "Possible outcomes are name-based hints only. Confirm that a "
                    "field truly represents the outcome you want to understand."
                )
                st.dataframe(
                    pd.DataFrame(signals["candidate_outcomes"]).rename(
                        columns={
                            "column": "Possible outcome",
                            "type": "Inferred type",
                            "distinct_values": "Distinct values",
                            "non_missing": "Non-missing rows",
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

    with quality_tab:
        st.markdown('<div id="analysis-quality"></div>', unsafe_allow_html=True)
        st.header("Data Quality & Validation")
        render_data_quality(dataset, column_names, quality)
        whitespace_columns = [
            str(column)
            for position, column in enumerate(dataset.columns)
            if dataset.iloc[:, position].map(
                lambda value: isinstance(value, str) and value != value.strip()
            ).any()
        ]

    with hygiene_tab:
        if duplicate_count or whitespace_columns:
            st.markdown('<div id="analysis-hygiene"></div>', unsafe_allow_html=True)
            st.subheader("Hygiene quick fixes")
            st.caption(
                "Preview these reversible edits on a separate copy. Duplicate rows "
                "may be valid events; confirm before using the exported script."
            )
            preview_column, export_column = st.columns(2)
            with preview_column:
                st.write(
                    f"{duplicate_count:,} exact duplicate row(s) · "
                    f"{len(whitespace_columns):,} field(s) with surrounding whitespace"
                )
                if st.button(
                    "Preview Cleaned Dataset",
                    key="preview_hygiene_quick_fixes",
                ):
                    try:
                        cleaned_preview, preview_counts = apply_cleaning_actions(
                            dataset,
                            trim_columns=whitespace_columns,
                            remove_duplicate_rows=duplicate_count > 0,
                        )
                        st.session_state["hygiene_preview"] = cleaned_preview
                        st.session_state["hygiene_preview_counts"] = preview_counts
                        st.session_state["hygiene_preview_signature"] = (
                            st.session_state.get("dataset_signature"),
                            tuple(whitespace_columns),
                            duplicate_count > 0,
                        )
                    except ValueError as error:
                        st.error(f"Could not preview the quick fixes: {error}")
            with export_column:
                st.caption("The exported script reads input.csv and writes cleaned_data.csv.")
                st.download_button(
                    "Export Cleaning Script (.py)",
                    data=quick_cleaning_script(
                        whitespace_columns,
                        duplicate_count > 0,
                    ),
                    file_name="adip_quick_clean.py",
                    mime="text/x-python",
                    key="export_hygiene_quick_fixes",
                )
            expected_preview_signature = (
                st.session_state.get("dataset_signature"),
                tuple(whitespace_columns),
                duplicate_count > 0,
            )
            if (
                st.session_state.get("hygiene_preview_signature")
                == expected_preview_signature
            ):
                preview = st.session_state["hygiene_preview"]
                preview_counts = st.session_state["hygiene_preview_counts"]
                st.markdown(
                    f"**Preview:** {len(dataset):,} → {len(preview):,} rows · "
                    f"{preview_counts['trimmed_values']:,} text value(s) trimmed · "
                    f"{preview_counts['removed_duplicate_rows']:,} duplicate row(s) removed"
                )
                st.dataframe(
                    preview.head(100),
                    hide_index=True,
                    use_container_width=True,
                )
        else:
            st.info(
                "No whitespace or exact duplicate rows were found; "
                "no quick fixes are suggested."
            )

    with quality_tab:
        quality_counts = quality.get("quality_finding_counts", {})
        total_findings = sum(quality_counts.values())
        if total_findings:
            explain_to_user(
                f"The automatic checks found {total_findings} pattern(s) worth a closer "
                f"look ({quality_counts.get('critical', 0)} critical, "
                f"{quality_counts.get('high', 0)} high, "
                f"{quality_counts.get('medium', 0)} medium, and "
                f"{quality_counts.get('low', 0)} low). These are warning signs, not "
                "proof the data is wrong. Check the evidence and decide whether it "
                "matters for your work. The business rules below only run after you "
                "choose what should be required or allowed."
            )
        else:
            explain_to_user(
                "The automatic checks did not spot common issues such as missing "
                "values, duplicates, or inconsistent types. This does not guarantee "
                "the data is correct; checks based on your business rules are only "
                "performed when you define those rules below."
            )

    with statistical_tab:
        st.markdown('<div id="analysis-statistics"></div>', unsafe_allow_html=True)
        st.header("Statistical Screening")
        st.subheader("Target association screening")
        st.write(
            "Screen each feature against one selected outcome using rank-based or "
            "non-parametric tests, report effect sizes, and adjust p-values for "
            "multiple testing with Benjamini–Hochberg false-discovery-rate control."
        )
        st.caption(
            "Associations are exploratory, not causal. Statistical significance is "
            "not the same as practical importance; effect-size scales differ by test. "
            "Rows are deterministically sampled above 10,000 complete pairs."
        )
        selected_target = st.selectbox(
            "Target / outcome for association screening",
            column_names,
            key="statistical_screen_target",
        )
        if st.button(
            "Run statistical screening",
            type="primary",
            key="run_statistical_screen",
        ):
            try:
                with st.spinner("Testing feature associations and adjusting p-values..."):
                    screen_results = screen_target_associations(
                        dataset,
                        selected_target,
                    )
                st.session_state["statistical_screen_results"] = screen_results
                st.session_state["statistical_screen_result_target"] = selected_target
                st.session_state["statistical_screen_result_signature"] = (
                    st.session_state.get("dataset_signature")
                )
            except (ValueError, TypeError, FloatingPointError) as error:
                st.error(f"Could not complete statistical screening: {error}")

        results_are_current = (
            st.session_state.get("statistical_screen_result_target") == selected_target
            and st.session_state.get("statistical_screen_result_signature")
            == st.session_state.get("dataset_signature")
        )
        if results_are_current:
            screen_results = st.session_state.get("statistical_screen_results", [])
            tested_results = [
                result for result in screen_results
                if result.get("FDR q-value") is not None
            ]
            if tested_results:
                significant_count = sum(
                    result["FDR q-value"] < 0.05
                    for result in tested_results
                )
                metric_columns = st.columns(3)
                metric_columns[0].metric("Features tested", len(tested_results))
                metric_columns[1].metric("FDR q < 0.05", significant_count)
                metric_columns[2].metric(
                    "Features not tested",
                    len(screen_results) - len(tested_results),
                )
                results_frame = pd.DataFrame(screen_results)
                results_frame["FDR q < 0.05"] = results_frame[
                    "FDR q-value"
                ].map(lambda value: value < 0.05 if value is not None else False)
                st.dataframe(
                    results_frame,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Effect size": st.column_config.NumberColumn(
                            "Effect size",
                            format="%.4f",
                        ),
                        "P-value": st.column_config.NumberColumn(
                            "P-value",
                            format="%.3g",
                        ),
                        "FDR q-value": st.column_config.NumberColumn(
                            "FDR q-value",
                            format="%.3g",
                        ),
                    },
                )
                st.download_button(
                    "Download statistical screening (CSV)",
                    results_frame.to_csv(index=False).encode("utf-8-sig"),
                    file_name="statistical_association_screen.csv",
                    mime="text/csv",
                )
                st.caption(
                    "Tests: Spearman rank correlation for numeric pairs; Kruskal–Wallis "
                    "for numeric outcomes across groups; chi-square/Fisher for "
                    "categorical pairs. Effect sizes are rho, epsilon-squared, and "
                    "bias-corrected Cramér's V respectively. FDR correction applies "
                    "across successfully tested features."
                )
            else:
                st.info(
                    "No feature associations could be tested. Review the status "
                    "messages below for type, group-size, or cardinality limits."
                )
                st.dataframe(
                    pd.DataFrame(screen_results),
                    hide_index=True,
                    use_container_width=True,
                )
        else:
            st.info("Choose an outcome and run screening to calculate adjusted results.")
        if results_are_current and tested_results:
            significant_features = [
                result["Feature"]
                for result in tested_results
                if result["FDR q-value"] < 0.05
            ]
            if significant_features:
                explain_to_user(
                    f"For the selected outcome, {len(significant_features)} feature(s) "
                    "showed a relationship strong enough to stand out after checking "
                    "for many simultaneous comparisons: "
                    + ", ".join(significant_features[:5])
                    + (", and others." if len(significant_features) > 5 else ". ")
                    + "This is a clue about which fields to examine—not proof that "
                    "they cause the outcome or will predict it well."
                )
            else:
                explain_to_user(
                    "None of the tested features stood out after accounting for the "
                    "number of comparisons. That does not prove there is no "
                    "relationship; the dataset may be too small, noisy, or missing "
                    "important information."
                )
        elif results_are_current:
            explain_to_user(
                "No reliable feature comparison could be made. Read the status notes "
                "in the table; common reasons include too few observations or too "
                "many distinct categories."
            )
        else:
            explain_to_user(
                "This check asks whether other columns vary alongside the outcome "
                "you choose. It can help prioritize questions, but it cannot establish "
                "cause or tell you whether a prediction model will work."
            )

    with conditional_tab:
        st.subheader("Conditional target DAG hypotheses")
        st.markdown('<div id="analysis-conditional"></div>', unsafe_allow_html=True)
        st.write(
            "Compare each feature with the selected outcome while adjusting for "
            "the other supported fields. This can help identify associations that "
            "persist beyond simple pairwise comparisons."
        )
        st.caption(
            "This is not a causal graph learned from data. Arrows from features to "
            "the selected outcome are an assumed direction for exploration, not "
            "proof of causation. Unmeasured confounders, reverse causality, "
            "nonlinear effects, interactions, and adjusting for mediators or "
            "colliders may change or bias these results. A causal analysis needs "
            "a defensible, expert-specified DAG and assumptions."
        )
        if st.button(
            "Map adjusted target relationships",
            type="primary",
            key="run_conditional_target_map",
        ):
            try:
                with st.spinner("Estimating adjusted target relationships..."):
                    causal_map = map_conditional_target_relationships(
                        dataset,
                        selected_target,
                    )
                st.session_state["conditional_target_map"] = causal_map
                st.session_state["conditional_target_map_target"] = selected_target
                st.session_state["conditional_target_map_signature"] = (
                    st.session_state.get("dataset_signature")
                )
            except (ValueError, TypeError, FloatingPointError) as error:
                st.error(f"Could not map adjusted target relationships: {error}")

        causal_map_is_current = (
            st.session_state.get("conditional_target_map_target") == selected_target
            and st.session_state.get("conditional_target_map_signature")
            == st.session_state.get("dataset_signature")
        )
        if causal_map_is_current:
            causal_map = st.session_state["conditional_target_map"]
            causal_results = causal_map["results"]
            causal_frame = pd.DataFrame(causal_results)
            if causal_map["edges"]:
                edge_features = [
                    edge["source"] for edge in causal_map["edges"]
                ]
                y_positions = np.linspace(0.9, -0.9, len(edge_features))
                figure = go.Figure()
                for y_position in y_positions:
                    figure.add_annotation(
                        x=0.82,
                        y=0,
                        ax=0.18,
                        ay=float(y_position),
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=1.5,
                        arrowcolor="#69b3a2",
                    )
                figure.add_trace(go.Scatter(
                    x=[0.18] * len(edge_features) + [0.82],
                    y=list(y_positions) + [0],
                    mode="markers+text",
                    text=edge_features + [selected_target],
                    textposition=["middle left"] * len(edge_features) + ["middle right"],
                    marker={
                        "size": [24] * len(edge_features) + [32],
                        "color": ["#69b3a2"] * len(edge_features) + ["#f4a261"],
                    },
                    hoverinfo="text",
                ))
                figure.update_layout(
                    title="Adjusted association hypotheses",
                    showlegend=False,
                    height=max(300, 70 * len(edge_features)),
                    xaxis={"visible": False, "range": [0, 1]},
                    yaxis={"visible": False, "range": [-1.15, 1.15]},
                    margin={"l": 30, "r": 100, "t": 50, "b": 20},
                )
                st.plotly_chart(
                    figure,
                    use_container_width=True,
                    key="conditional_target_dag",
                )
            else:
                st.info(
                    "No adjusted feature associations met the 5% false-discovery "
                    "threshold. This is not evidence that causal effects are absent."
                )
            st.dataframe(
                causal_frame,
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Download adjusted target map (CSV)",
                causal_frame.to_csv(index=False).encode("utf-8-sig"),
                file_name="adjusted_target_relationships.csv",
                mime="text/csv",
                key="download_adjusted_target_map",
            )
            model_name = (
                "ordinary least squares"
                if causal_map["target_type"] == "numeric"
                else "logistic/multinomial regression"
            )
            st.caption(
                f"Conditional tests use {model_name} and adjust p-values across "
                "features with Benjamini–Hochberg FDR. Numeric effect size is "
                "partial R-squared; categorical effect size is deviance improvement. "
                "Rows are deterministically sampled above 5,000."
            )
            if causal_map["sampled"]:
                st.warning(
                    f"Analysis used a deterministic sample of "
                    f"{causal_map['observations']:,} rows."
                )
            if causal_map["skipped"]:
                with st.expander(
                    f"Features not analyzed ({len(causal_map['skipped'])})"
                ):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Feature": name, "Reason": reason}
                                for name, reason in causal_map["skipped"].items()
                            ]
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
        else:
            st.info("Choose an outcome and map adjusted relationships to build the DAG hypotheses.")

    with readiness_tab:
        st.markdown('<div id="analysis-readiness"></div>', unsafe_allow_html=True)
        st.header("Model Readiness")
        render_model_readiness(dataset, column_names)

    with anomaly_tab:
        st.markdown('<div id="analysis-anomalies"></div>', unsafe_allow_html=True)
        st.header("Multivariate Anomalies")
        render_multivariate_anomalies(dataset, column_names)

    with cohort_tab:
        st.markdown('<div id="analysis-cohorts"></div>', unsafe_allow_html=True)
        st.header("Representativeness")
        render_representativeness(dataset, column_names)

    with tab1:
        st.markdown('<div id="analysis-preview"></div>', unsafe_allow_html=True)
        st.header("Data Preview & Schema")
        preview_mode = st.radio(
            "Viewing mode",
            ("First 10 Rows (Head)", "Last 10 Rows (Tail)", "Random Sample (10 Rows)"),
            horizontal=True,
            key="analysis_preview_mode",
        )
        if preview_mode == "First 10 Rows (Head)":
            preview = dataset.head(10)
        elif preview_mode == "Last 10 Rows (Tail)":
            preview = dataset.tail(10)
        else:
            preview = dataset.sample(n=min(10, len(dataset)), random_state=42)
        st.dataframe(preview, use_container_width=True)

        schema_rows = []
        for position, column_name in enumerate(column_names):
            series = dataset.iloc[:, position]
            try:
                unique_count = int(series.nunique(dropna=True))
            except (TypeError, ValueError):
                unique_count = int(series.dropna().map(repr).nunique())
            schema_rows.append({
                "Column Name": column_name,
                "Data Type": str(series.dtype),
                "Non-Null Count": int(series.notna().sum()),
                "Null Count": int(series.isna().sum()),
                "Unique Values Count": unique_count,
            })
        st.subheader("Schema Summary")
        st.dataframe(
            pd.DataFrame(schema_rows),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"{metadata.get('row_count', len(dataset)):,} rows · "
            f"{metadata.get('column_count', len(dataset.columns)):,} columns · "
            f"{metadata.get('memory_usage_mb', 0):.2f} MB · "
            f"{quality.get('duplicate_row_count', 0):,} duplicate rows"
        )
        explain_to_user(
            "This is a quick look at what one row contains and how each column is "
            "stored. Use the preview to spot unexpected values; the schema counts "
            "show how much information is available in each column. A field's stored "
            "type may not match what it means in your business."
        )
    with meaning_tab:
        st.markdown('<div id="analysis-meaning"></div>', unsafe_allow_html=True)
        st.subheader("Meaning of columns")
        st.write(
            "These are conservative hints for values that may be encoded as text. "
            "They do not change the uploaded data or automatically decide how a "
            "field should be interpreted."
        )
        meaning_findings = build_column_meaning_findings(dataset)
        if meaning_findings:
            meaning_rows = [
                {
                    "Column": finding["columns"][0],
                    "Possible meaning": finding["signal"],
                    "Coverage": (
                        f"{finding['evidence']['matching_values']:,}/"
                        f"{finding['evidence']['non_missing_values']:,} "
                        f"({finding['evidence']['coverage_percent']:.1f}%)"
                    ),
                    "Examples": ", ".join(finding["evidence"]["examples"]),
                    "Evidence": finding["evidence"]["detail"],
                    "Suggested next check": finding["suggested_next_check"],
                }
                for finding in meaning_findings
            ]
            st.dataframe(
                pd.DataFrame(meaning_rows),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Coverage is the share of non-missing values matching the hint; it "
                "is not a confidence score or a judgment of business importance."
            )
        else:
            st.success("No common text-encoded semantic patterns were detected.")

    with tab2:
        st.markdown('<div id="analysis-numeric"></div>', unsafe_allow_html=True)
        st.header("Numeric Diagnostics")
        numeric_frame = dataset.select_dtypes(include=["number"])
        if numeric_frame.shape[1] == 0:
            st.info("No numeric columns detected.")
            explain_to_user(
                "This section summarizes number-like fields. There are no columns "
                "stored as numeric values in this dataset, so these checks cannot run."
            )
        else:
            numeric_rows = []
            chartable_columns = []
            for position in range(dataset.shape[1]):
                series = dataset.iloc[:, position]
                if (
                    not pd.api.types.is_numeric_dtype(series.dtype)
                    or pd.api.types.is_bool_dtype(series.dtype)
                    or pd.api.types.is_complex_dtype(series.dtype)
                ):
                    continue
                numeric_values = pd.to_numeric(series, errors="coerce")
                finite_mask = (
                    numeric_values.notna() & np.isfinite(numeric_values)
                ).fillna(False)
                finite_values = numeric_values[finite_mask]
                name = column_names[position]
                chartable_columns.append((name, position))
                if finite_values.empty:
                    numeric_rows.append({
                        "Column Name": name,
                        "Mean": None,
                        "Median": None,
                        "Min": None,
                        "Max": None,
                        "Standard Deviation": None,
                        "Skewness": None,
                        "P01": None,
                        "P25": None,
                        "P75": None,
                        "P99": None,
                        "Zero (%)": None,
                        "IQR Outlier Count": None,
                        "Skew status": "No finite values",
                        "Distribution": [],
                        "Diagnostic": "No finite values",
                    })
                    continue

                q1 = finite_values.quantile(0.25)
                q3 = finite_values.quantile(0.75)
                iqr = q3 - q1
                outlier_count = int(
                    (
                        (finite_values < q1 - 1.5 * iqr)
                        | (finite_values > q3 + 1.5 * iqr)
                    ).sum()
                )
                skewness = finite_values.skew()
                zero_percentage = float((finite_values == 0).mean() * 100)
                diagnostics = []
                if pd.notna(skewness) and abs(skewness) > 2:
                    diagnostics.append("highly skewed")
                    skew_status = "🔴 High skew"
                elif pd.notna(skewness) and abs(skewness) > 1:
                    diagnostics.append("moderately skewed")
                    skew_status = "🟠 Moderate skew"
                else:
                    skew_status = "Normal"
                if zero_percentage >= 50:
                    diagnostics.append("zero-inflated")
                if finite_values.nunique() <= 1:
                    diagnostics.append("near-constant")
                histogram_bins = min(
                    12,
                    max(2, int(np.sqrt(len(finite_values)))),
                )
                histogram_counts, _ = np.histogram(
                    finite_values.to_numpy(dtype=float),
                    bins=histogram_bins,
                )
                numeric_rows.append({
                    "Column Name": name,
                    "Mean": finite_values.mean(),
                    "Median": finite_values.median(),
                    "Min": finite_values.min(),
                    "Max": finite_values.max(),
                    "Standard Deviation": finite_values.std(),
                    "Skewness": skewness,
                    "P01": finite_values.quantile(0.01),
                    "P25": q1,
                    "P75": q3,
                    "P99": finite_values.quantile(0.99),
                    "Zero (%)": zero_percentage,
                    "IQR Outlier Count": outlier_count,
                    "Skew status": skew_status,
                    "Distribution": histogram_counts.tolist(),
                    "Diagnostic": ", ".join(diagnostics) if diagnostics else "—",
                })

            if numeric_rows:
                numeric_config = {
                    column: st.column_config.NumberColumn(
                        column,
                        format="%.2f",
                    )
                    for column in (
                        "Mean",
                        "Median",
                        "Min",
                        "Max",
                        "Standard Deviation",
                        "Skewness",
                        "P01",
                        "P25",
                        "P75",
                        "P99",
                    )
                }
                numeric_config["Zero (%)"] = st.column_config.NumberColumn(
                    "Zero (%)",
                    format="%.2f%%",
                )
                numeric_config["IQR Outlier Count"] = st.column_config.NumberColumn(
                    "IQR Outlier Count",
                    format="%d",
                )
                numeric_table = pd.DataFrame(numeric_rows)
                line_chart_column = getattr(
                    st.column_config,
                    "LineChartColumn",
                    None,
                )
                if line_chart_column is not None:
                    numeric_config["Distribution"] = line_chart_column(
                        "Distribution",
                        y_min=0,
                    )
                else:
                    numeric_table["Distribution"] = numeric_table[
                        "Distribution"
                    ].map(numeric_sparkline)
                st.dataframe(
                    numeric_table,
                    hide_index=True,
                    use_container_width=True,
                    column_config=numeric_config,
                )
            if numeric_frame.shape[1] > len(chartable_columns):
                st.info("Complex-valued numeric columns are listed as numeric but are not charted.")
            if chartable_columns:
                selected_label = st.selectbox(
                    "Numeric column distribution",
                    [label for label, _ in chartable_columns],
                    key="analysis_numeric_column",
                )
                selected_position = next(
                    position
                    for label, position in chartable_columns
                    if label == selected_label
                )
                use_log_scale = st.checkbox(
                    "Use logarithmic X axis",
                    key="analysis_numeric_log_scale",
                )
                values = pd.to_numeric(
                    dataset.iloc[:, selected_position], errors="coerce"
                )
                all_finite_mask = (values.notna() & np.isfinite(values)).fillna(False)
                plot_mask = all_finite_mask.copy()
                if use_log_scale:
                    plot_mask &= values > 0
                chart_data = dataset.loc[plot_mask].copy()
                chart_data[selected_label] = values[plot_mask]
                finite_data = dataset.loc[all_finite_mask].copy()
                finite_data[selected_label] = values[all_finite_mask]
                st.markdown(f"**Distribution: {selected_label}**")
                if use_log_scale:
                    st.caption("Log scale excludes zero and negative values from this chart.")
                if chart_data.empty:
                    st.info("This column has no finite numeric values to chart.")
                else:
                    figure = px.histogram(
                        chart_data,
                        x=selected_label,
                        marginal="box",
                        nbins=30,
                        title=f"Distribution of {selected_label}",
                        template="plotly_dark",
                    )
                    figure.update_layout(hovermode="closest")
                    if use_log_scale:
                        figure.update_xaxes(type="log")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="numeric_distribution_chart",
                    )

                    selected_values = finite_data[selected_label]
                    q1 = selected_values.quantile(0.25)
                    q3 = selected_values.quantile(0.75)
                    iqr = q3 - q1
                    outlier_mask = (
                        (selected_values < q1 - 1.5 * iqr)
                        | (selected_values > q3 + 1.5 * iqr)
                    )
                    with st.expander("View outlier records"):
                        outliers = finite_data.loc[outlier_mask]
                        if outliers.empty:
                            st.success("No IQR outlier records found.")
                        else:
                            st.caption(f"{len(outliers):,} outlier records")
                            st.dataframe(outliers, use_container_width=True)
                selected_values = finite_data[selected_label]
                if not selected_values.empty:
                    median = float(selected_values.median())
                    mean = float(selected_values.mean())
                    explain_to_user(
                        f"For {selected_label}, a typical value is around "
                        f"{median:.4g} (the median). The average is {mean:.4g}; if "
                        "these are far apart, a few unusually large or small values "
                        "may be pulling the average. The marked outliers are worth "
                        "checking, but may still be valid."
                    )
                else:
                    explain_to_user(
                        f"{selected_label} has no usable numeric values to summarize."
                    )
            else:
                explain_to_user(
                    "Numeric summaries describe the typical value, spread, and "
                    "unusually high or low values. Unusual values are investigation "
                    "leads, not automatically errors."
                )

    with tab3:
        st.markdown('<div id="analysis-categorical"></div>', unsafe_allow_html=True)
        st.header("Categorical Features")
        categorical_frame = dataset.select_dtypes(
            include=["object", "category", "string"]
        )
        if categorical_frame.shape[1] == 0:
            st.info("No categorical columns detected.")
            explain_to_user(
                "This section compares text-like groups such as status, region, or "
                "product type. No categorical fields were detected, so there are no "
                "groups to summarize."
            )
        else:
            categorical_rows = []
            for position in range(dataset.shape[1]):
                series = dataset.iloc[:, position]
                if position >= len(column_names):
                    continue
                if not (
                    pd.api.types.is_object_dtype(series.dtype)
                    or pd.api.types.is_string_dtype(series.dtype)
                    or isinstance(series.dtype, pd.CategoricalDtype)
                ):
                    continue
                try:
                    top_values = series.value_counts(dropna=True).head(3)
                    top_summary = ", ".join(
                        f"{value!r}: {int(count)}"
                        for value, count in top_values.items()
                    )
                    unique_count = int(series.nunique(dropna=True))
                    counts_all = series.value_counts(dropna=True)
                    non_missing_count = int(counts_all.sum())
                    rare_count = int((counts_all < max(5, len(series) * 0.01)).sum())
                    normalized_variants = {}
                    for value in series.dropna():
                        if not isinstance(value, str):
                            continue
                        normalized = value.strip().casefold()
                        normalized_variants.setdefault(normalized, set()).add(value)
                    inconsistent_variants = [
                        sorted(variants)[:4]
                        for variants in normalized_variants.values()
                        if len(variants) > 1
                    ]
                except (TypeError, ValueError):
                    top_summary = "Unable to summarize values"
                    unique_count = 0
                    non_missing_count = 0
                    rare_count = 0
                    inconsistent_variants = []
                non_null = series.dropna()
                try:
                    has_whitespace = bool(
                        non_null.map(
                            lambda value: isinstance(value, str)
                            and value != value.strip()
                        ).any()
                    )
                except (TypeError, ValueError):
                    has_whitespace = False
                categorical_rows.append({
                    "Column Name": column_names[position],
                    "Cardinality (Unique Count)": unique_count,
                    "Unique (%)": (
                        unique_count * 100 / non_missing_count
                        if non_missing_count
                        else None
                    ),
                    "Top 3 Most Frequent Values": top_summary or "—",
                    "Rare Categories": rare_count,
                    "Whitespace Anomaly": "Detected" if has_whitespace else "None",
                    "Case/Whitespace Variants": (
                        "; ".join(str(values) for values in inconsistent_variants[:3])
                        if inconsistent_variants
                        else "None"
                    ),
                    "High Cardinality": (
                        "Review"
                        if unique_count > 50
                        or (non_missing_count and unique_count / non_missing_count > 0.5)
                        else "No"
                    ),
                })
            st.dataframe(
                pd.DataFrame(categorical_rows),
                hide_index=True,
                use_container_width=True,
            )
            categorical_names = [
                name
                for position, name in enumerate(column_names)
                if pd.api.types.is_object_dtype(dataset.iloc[:, position].dtype)
                or pd.api.types.is_string_dtype(dataset.iloc[:, position].dtype)
                or isinstance(dataset.iloc[:, position].dtype, pd.CategoricalDtype)
            ]
            if categorical_names:
                selected_cat_col = st.selectbox(
                    "Category frequency distribution",
                    categorical_names,
                    key="analysis_category_column",
                )
                selected_position = column_names.index(selected_cat_col)
                counts = (
                    dataset.iloc[:, selected_position]
                    .dropna()
                    .astype(str)
                    .value_counts()
                    .head(50)
                )
                if counts.empty:
                    st.info("No non-missing categories are available to chart.")
                else:
                    counts_df = counts.rename_axis("category").reset_index(name="count")
                    figure = px.bar(
                        counts_df,
                        x="count",
                        y="category",
                        orientation="h",
                        title=f"Class Distribution: {selected_cat_col}",
                        template="plotly_dark",
                    )
                    figure.update_layout(
                        yaxis={"categoryorder": "total ascending"},
                        hovermode="closest",
                    )
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="categorical_frequency_chart",
                    )
                if counts.empty:
                    explain_to_user(
                        f"{selected_cat_col} has no non-missing categories to compare."
                    )
                else:
                    most_common = str(counts.index[0])
                    common_share = float(
                        counts.iloc[0]
                        / dataset.iloc[:, selected_position].notna().sum()
                    )
                    explain_to_user(
                        f"In {selected_cat_col}, the most common value is "
                        f"{most_common!r} ({common_share:.1%} of records with a value). "
                        "A category that dominates may reflect the real population, "
                        "or it may mean less common groups have limited data. Check "
                        "whether the balance matches what you expect."
                    )
            else:
                explain_to_user(
                    "Category summaries show which labels are common or rare. Rare "
                    "labels may be meaningful groups, spelling variations, or "
                    "individual records; check their meaning before combining them."
                )

    with tab4:
        st.markdown('<div id="analysis-missingness"></div>', unsafe_allow_html=True)
        st.header("Missingness & Dynamics")
        missing_rows = []
        for position, column_name in enumerate(column_names):
            series = dataset.iloc[:, position]
            null_count = int(series.isna().sum())
            if null_count:
                missing_rows.append({
                    "Column Name": column_name,
                    "Null Count": null_count,
                    "Missing (%)": null_count * 100.0 / len(dataset) if len(dataset) else 0.0,
                })
        if missing_rows:
            missing_table = pd.DataFrame(missing_rows).sort_values(
                "Missing (%)", ascending=False
            )
            st.subheader("Missingness breakdown")
            st.bar_chart(missing_table.set_index("Column Name")[["Missing (%)"]])
            st.dataframe(missing_table, hide_index=True, use_container_width=True)
        else:
            st.success("No missing values detected in this dataset.")

        st.subheader("Missingness patterns")
        missing_mask = dataset.isna()
        if missing_mask.any(axis=None):
            pattern_sampled = len(missing_mask) > 10_000
            if pattern_sampled:
                missing_mask = missing_mask.sample(n=10_000, random_state=0)
            missing_patterns = (
                missing_mask.astype("int8")
                .value_counts(sort=True)
                .head(10)
                .rename("Rows")
                .reset_index()
            )
            missing_patterns["Missing columns"] = missing_patterns.apply(
                lambda row: ", ".join(
                    str(column_names[position])
                    for position, is_missing in enumerate(row.iloc[:-1].tolist())
                    if is_missing
                )
                or "(none)",
                axis=1,
            )
            st.dataframe(
                missing_patterns[["Missing columns", "Rows"]],
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Shows the ten most common row-level combinations of missing values"
                + (" in a deterministic 10,000-row sample." if pattern_sampled else ".")
            )
        else:
            st.write("No row-level missingness patterns to summarize.")

        st.subheader("Duplicate records by selected keys")
        duplicate_key_columns = st.multiselect(
            "Select columns that should uniquely identify a record",
            column_names,
            key="analysis_duplicate_keys",
        )
        if duplicate_key_columns:
            key_mask = dataset.duplicated(
                subset=duplicate_key_columns,
                keep=False,
            )
            duplicate_key_rows = dataset.loc[key_mask]
            if duplicate_key_rows.empty:
                st.success("No duplicate key combinations found.")
            else:
                st.warning(
                    f"{len(duplicate_key_rows):,} rows share a duplicate key combination "
                    f"across {len(duplicate_key_columns)} selected column(s)."
                )
                st.dataframe(duplicate_key_rows.head(100), use_container_width=True)
        else:
            st.info("Select one or more key columns to check business-key duplicates.")

        st.subheader("Data integrity checks")
        integrity_findings = []
        identifier_candidates = []
        text_columns = []
        for position, column_name in enumerate(column_names):
            series = dataset.iloc[:, position]
            non_null = series.dropna()
            if pd.api.types.is_numeric_dtype(series.dtype):
                numeric_values = pd.to_numeric(series, errors="coerce")
                non_finite_count = int(
                    (numeric_values.notna() & ~np.isfinite(numeric_values)).sum()
                )
                if non_finite_count:
                    integrity_findings.append({
                        "Column": column_name,
                        "Finding": "Non-finite numeric values",
                        "Count": non_finite_count,
                        "Details": "Contains +inf or -inf, which can distort statistics and models.",
                    })
            if is_categorical_dtype(series.dtype):
                string_values = non_null[non_null.map(lambda value: isinstance(value, str))]
                whitespace_count = int(
                    string_values.map(lambda value: value != value.strip()).sum()
                )
                if whitespace_count:
                    integrity_findings.append({
                        "Column": column_name,
                        "Finding": "Leading/trailing whitespace",
                        "Count": whitespace_count,
                        "Details": "Values may represent the same category with different spacing.",
                    })
                name_suggests_id = bool(
                    re.search(
                        r"(^|[_\s-])(id|uuid|key|code)($|[_\s-])",
                        str(column_name),
                        flags=re.IGNORECASE,
                    )
                )
                uniqueness = (
                    float(non_null.nunique(dropna=True)) / len(non_null)
                    if len(non_null)
                    else 0
                )
                if len(dataset) > 1 and (
                    name_suggests_id or uniqueness >= 0.95
                ):
                    identifier_candidates.append({
                        "Column": column_name,
                        "Unique (%)": round(uniqueness * 100, 2),
                        "Name hint": "ID-like name" if name_suggests_id else "High uniqueness",
                    })
                if len(string_values):
                    average_length = string_values.map(len).mean()
                    if average_length >= 80:
                        text_columns.append({
                            "Column": column_name,
                            "Average length": round(float(average_length), 1),
                            "Unique values": int(string_values.nunique()),
                        })

        integrity_left, integrity_right = st.columns(2)
        with integrity_left:
            st.markdown("**Likely identifier columns**")
            if identifier_candidates:
                st.dataframe(
                    pd.DataFrame(identifier_candidates),
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption("Identifier-like fields can cause leakage or add little predictive value.")
            else:
                st.write("No likely identifier columns detected.")
            st.markdown("**Potential free-text columns**")
            if text_columns:
                st.dataframe(pd.DataFrame(text_columns), hide_index=True, use_container_width=True)
            else:
                st.write("No long-text columns detected.")
        with integrity_right:
            st.markdown("**Value integrity warnings**")
            if integrity_findings:
                st.dataframe(
                    pd.DataFrame(integrity_findings),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.success("No common value-integrity issues detected.")

    with correlation_tab:
        st.markdown('<div id="analysis-correlation"></div>', unsafe_allow_html=True)
        st.subheader("Numeric correlation")
        all_real_numeric_positions = [
            position
            for position, dtype in enumerate(dataset.dtypes)
            if pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
        ]
        original_column_positions = all_real_numeric_positions[:50]
        real_numeric = dataset.iloc[:, original_column_positions].replace(
            [np.inf, -np.inf], np.nan
        )
        correlation_was_sampled = len(real_numeric) > 10_000
        if correlation_was_sampled:
            real_numeric = real_numeric.sample(n=10_000, random_state=0)
        real_numeric.columns = [
            column_names[position] for position in original_column_positions
        ]
        if real_numeric.shape[1] < 2:
            st.info("At least two real numeric columns are needed for correlation analysis.")
        else:
            correlation = real_numeric.corr(method="pearson", min_periods=2)
            heatmap = px.imshow(
                correlation,
                text_auto=".3f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pearson Correlation Heatmap",
                template="plotly_dark",
            )
            st.plotly_chart(
                heatmap,
                use_container_width=True,
                key="numeric_correlation_heatmap",
            )
            pair_rows = []
            for left_index, left_name in enumerate(correlation.columns):
                for right_index in range(left_index + 1, len(correlation.columns)):
                    right_name = correlation.columns[right_index]
                    coefficient = correlation.iloc[left_index, right_index]
                    if pd.notna(coefficient) and abs(float(coefficient)) > 0.85:
                        pair_rows.append({
                            "Column 1": str(left_name),
                            "Column 2": str(right_name),
                            "Pearson r": float(coefficient),
                            "Pair Count": int(
                                real_numeric.iloc[:, [left_index, right_index]]
                                .dropna()
                                .shape[0]
                            ),
                        })
            if pair_rows:
                st.warning("Strongly correlated features may indicate multicollinearity (|r| > 0.85).")
                st.dataframe(
                    pd.DataFrame(pair_rows),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.success("No numeric column pairs exceed |r| > 0.85.")
            st.caption(
                f"Correlation uses {real_numeric.shape[0]:,} rows and "
                f"{real_numeric.shape[1]:,} numeric columns."
                + (
                    f" {len(all_real_numeric_positions) - real_numeric.shape[1]} columns omitted; "
                    if len(all_real_numeric_positions) > real_numeric.shape[1]
                    else " "
                )
                + ("Rows sampled deterministically." if correlation_was_sampled else "All rows used.")
            )
        if missing_rows:
            most_missing = missing_table.iloc[0]
            explain_to_user(
                f"{most_missing['Column Name']} has the most missing information "
                f"({most_missing['Missing (%)']:.1f}% of its values). Check whether "
                "those records share a time period, group, or collection source before "
                "deciding how to handle them. Correlated number fields move together; "
                "that may reflect overlap, but does not show that one causes the other."
            )
        else:
            explain_to_user(
                "Every field has a value in every row. The correlation view highlights "
                "number fields that move together; this can suggest overlap or a "
                "relationship, but does not explain why they move together."
            )

    with tab5:
        st.markdown('<div id="analysis-relationships"></div>', unsafe_allow_html=True)
        st.markdown('<div id="analysis-bivariate"></div>', unsafe_allow_html=True)
        st.header("Bivariate & Relationship Explorer")
        st.subheader("Explore relationships between features")
        numeric_positions = [
            position
            for position, dtype in enumerate(dataset.dtypes)
            if pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
        ]
        categorical_positions = [
            position
            for position, dtype in enumerate(dataset.dtypes)
            if pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ]
        categorical_names = [
            column_names[position] for position in categorical_positions
        ]

        if len(dataset.columns) < 2:
            st.info("At least two columns are needed to explore relationships.")
            explain_to_user(
                "At least two fields are needed to compare how values change together."
            )
        else:
            select_x, select_y, select_color = st.columns(3)
            with select_x:
                col_x = st.selectbox(
                    "X feature",
                    column_names,
                    key="relationship_x",
                )
            with select_y:
                y_options = [name for name in column_names if name != col_x]
                col_y = st.selectbox(
                    "Y feature",
                    y_options,
                    key="relationship_y",
                )
            color_options = ["None"] + [
                name for name in categorical_names if name not in (col_x, col_y)
            ]
            with select_color:
                color_choice = st.selectbox(
                    "Color by (optional)",
                    color_options,
                    key="relationship_color",
                )
            color_by = color_choice if color_choice != "None" else None

            x_position = column_names.index(col_x)
            y_position = column_names.index(col_y)
            x_numeric = x_position in numeric_positions
            y_numeric = y_position in numeric_positions
            x_categorical = x_position in categorical_positions
            y_categorical = y_position in categorical_positions
            if x_numeric and y_numeric:
                numeric_pair = dataset[[col_x, col_y]].replace(
                    [np.inf, -np.inf], np.nan
                )
                if color_by:
                    numeric_pair[color_by] = dataset[color_by]
                numeric_pair = numeric_pair.dropna(subset=[col_x, col_y])
                if numeric_pair.empty:
                    st.info("No finite paired values are available to plot.")
                else:
                    try:
                        figure = px.scatter(
                            numeric_pair,
                            x=col_x,
                            y=col_y,
                            color=color_by,
                            trendline="ols",
                            title=f"{col_y} vs {col_x}",
                            template="plotly_dark",
                        )
                    except (ValueError, ImportError):
                        figure = px.scatter(
                            numeric_pair,
                            x=col_x,
                            y=col_y,
                            color=color_by,
                            title=f"{col_y} vs {col_x}",
                            template="plotly_dark",
                        )
                    figure.update_layout(hovermode="closest")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="relationship_scatter_chart",
                    )
            elif x_categorical and y_numeric:
                box_data = dataset[[col_x, col_y]].replace(
                    [np.inf, -np.inf], np.nan
                )
                if color_by:
                    box_data[color_by] = dataset[color_by]
                box_data = box_data.dropna(subset=[col_x, col_y])
                if box_data.empty:
                    st.info("No usable categorical/numeric pairs are available to plot.")
                else:
                    figure = px.box(
                        box_data,
                        x=col_x,
                        y=col_y,
                        color=color_by,
                        points="outliers",
                        title=f"{col_y} by {col_x}",
                        template="plotly_dark",
                    )
                    figure.update_layout(hovermode="closest")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="relationship_box_chart_category_x",
                    )
                    eta_squared, group_summary = numeric_category_summary(
                        box_data[col_x], box_data[col_y]
                    )
                    if eta_squared is not None:
                        st.metric("Category effect size (η²)", f"{eta_squared:.3f}")
                        st.caption("η² is the share of numeric variance associated with these groups; it is descriptive, not causal.")
                        small_groups = group_summary[group_summary["count"] < 5]
                        if not small_groups.empty:
                            st.warning("Some groups have fewer than five observations; their summaries may be unstable.")
                        st.dataframe(
                            group_summary.rename(columns={
                                "category": "Category",
                                "count": "Count",
                                "mean": "Mean",
                                "median": "Median",
                                "std": "Standard deviation",
                            }),
                            hide_index=True,
                            use_container_width=True,
                        )
            elif x_numeric and y_categorical:
                box_data = dataset[[col_x, col_y]].replace(
                    [np.inf, -np.inf], np.nan
                )
                if color_by:
                    box_data[color_by] = dataset[color_by]
                box_data = box_data.dropna(subset=[col_x, col_y])
                if box_data.empty:
                    st.info("No usable categorical/numeric pairs are available to plot.")
                else:
                    figure = px.box(
                        box_data,
                        x=col_y,
                        y=col_x,
                        color=color_by,
                        points="outliers",
                        title=f"{col_x} by {col_y}",
                        template="plotly_dark",
                    )
                    figure.update_layout(hovermode="closest")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="relationship_box_chart_numeric_x",
                    )
                    eta_squared, group_summary = numeric_category_summary(
                        box_data[col_y], box_data[col_x]
                    )
                    if eta_squared is not None:
                        st.metric("Category effect size (η²)", f"{eta_squared:.3f}")
                        st.caption("η² is the share of numeric variance associated with these groups; it is descriptive, not causal.")
                        small_groups = group_summary[group_summary["count"] < 5]
                        if not small_groups.empty:
                            st.warning("Some groups have fewer than five observations; their summaries may be unstable.")
                        st.dataframe(
                            group_summary.rename(columns={
                                "category": "Category",
                                "count": "Count",
                                "mean": "Mean",
                                "median": "Median",
                                "std": "Standard deviation",
                            }),
                            hide_index=True,
                            use_container_width=True,
                        )
            elif x_categorical and y_categorical:
                st.caption("Category proportions are normalized within each X category.")
                cross_left = limit_categories(dataset[col_x])
                cross_right = limit_categories(dataset[col_y])
                cross_tab = pd.crosstab(
                    cross_left,
                    cross_right,
                    normalize="index",
                    dropna=True,
                )
                if cross_tab.empty:
                    st.info("No non-missing category pairs are available to plot.")
                else:
                    association = cramers_v(cross_left, cross_right)
                    if association is not None:
                        st.metric("Categorical association (Cramér's V)", f"{association:.3f}")
                        st.caption("Cramér's V ranges from 0 (no association) to 1 (strong association); categories above 50 levels are grouped into Other.")
                    normalized_data = (
                        cross_tab.rename_axis(col_x)
                        .reset_index()
                        .melt(id_vars=col_x, var_name=col_y, value_name="proportion")
                    )
                    figure = px.bar(
                        normalized_data,
                        x=col_x,
                        y="proportion",
                        color=col_y,
                        barmode="group",
                        title=f"Normalized {col_y} Distribution by {col_x}",
                        template="plotly_dark",
                    )
                    figure.update_layout(hovermode="closest")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="relationship_categorical_chart",
                    )
            else:
                st.info(
                    "Choose two numeric columns, one numeric and one categorical "
                    "column, or two categorical columns."
                )
            explain_to_user(
                f"The chart shows how {col_x} and {col_y} appear together in the "
                "available records. A visible pattern can help you decide what to "
                "investigate next, but it does not prove that one field causes the "
                "other. Check group sizes and unusual records before drawing a conclusion."
            )

    with tab6:
        st.markdown('<div id="analysis-time-target"></div>', unsafe_allow_html=True)
        st.header("Time & Target Analysis")
        st.subheader("Date and time patterns")
        st.session_state.pop("analysis_time_series_result", None)
        st.session_state.pop("analysis_time_series_signature", None)
        date_candidates = []
        parsed_date_columns = {}
        for position, column_name in enumerate(column_names):
            series = dataset.iloc[:, position]
            if parse_datetime_sample(series, column_name):
                try:
                    parsed_dates = parse_analysis_dates(series, column_name)
                except (TypeError, ValueError, OverflowError):
                    continue
                if parsed_dates.notna().any():
                    date_candidates.append((column_name, position))
                    parsed_date_columns[column_name] = parsed_dates

        if not date_candidates:
            st.info("No native or reliably parseable date/time columns detected.")
        else:
            selected_date = st.selectbox(
                "Date/time column",
                [name for name, _ in date_candidates],
                key="analysis_date_column",
            )
            parsed_dates = parsed_date_columns[selected_date]
            valid_dates = parsed_dates.dropna()
            selected_date_position = next(
                position
                for name, position in date_candidates
                if name == selected_date
            )
            original_dates = dataset.iloc[:, selected_date_position]
            invalid_date_count = int(
                (parsed_dates.isna() & original_dates.notna()).sum()
            )
            if valid_dates.empty:
                st.info("No valid dates could be parsed from this column.")
            else:
                duplicate_timestamp_count = int(valid_dates.duplicated().sum())
                date_metrics = st.columns(5)
                date_metrics[0].metric("Valid dates", f"{len(valid_dates):,}")
                date_metrics[1].metric(
                    "Unparseable values", f"{max(0, invalid_date_count):,}"
                )
                date_metrics[2].metric("Duplicate timestamps", f"{duplicate_timestamp_count:,}")
                date_metrics[3].metric("Earliest", str(valid_dates.min()))
                date_metrics[4].metric("Latest", str(valid_dates.max()))

                date_span_days = max(
                    1,
                    int((valid_dates.max() - valid_dates.min()).total_seconds() / 86400),
                )
                default_frequency = (
                    "D" if date_span_days <= 90
                    else "W" if date_span_days <= 730
                    else "MS"
                )
                frequency_label = st.selectbox(
                    "Analysis time grain",
                    ["Daily", "Weekly", "Monthly"],
                    index={"D": 0, "W": 1, "MS": 2}[default_frequency],
                    key="analysis_ts_frequency",
                )
                frequency = {
                    "Daily": "D",
                    "Weekly": "W",
                    "Monthly": "MS",
                }[frequency_label]
                numeric_measure_options = [
                    column_names[position]
                    for position, dtype in enumerate(dataset.dtypes)
                    if pd.api.types.is_numeric_dtype(dtype)
                    and not pd.api.types.is_bool_dtype(dtype)
                    and not pd.api.types.is_complex_dtype(dtype)
                ]
                metric_options = ["Record counts"] + numeric_measure_options
                selected_metric = st.selectbox(
                    "Metric to analyze over time",
                    metric_options,
                    key="analysis_ts_metric",
                )
                aggregation = "Count rows"
                measure_column = None
                if selected_metric != "Record counts":
                    measure_column = selected_metric
                    aggregation = st.selectbox(
                        "Period aggregation",
                        ["Mean", "Sum"],
                        key="analysis_ts_aggregation",
                    )
                categorical_time_options = [
                    column_names[position]
                    for position, dtype in enumerate(dataset.dtypes)
                    if is_categorical_dtype(dtype)
                ]
                categorical_selector_options = ["None"] + categorical_time_options
                selected_time_category = st.selectbox(
                    "Optional category to monitor for distribution drift",
                    categorical_selector_options,
                    key="analysis_ts_category",
                )
                selected_time_category = (
                    None if selected_time_category == "None"
                    else selected_time_category
                )
                try:
                    time_series_results = analyze_time_series(
                        dataset,
                        parsed_dates,
                        measure_column=measure_column,
                        aggregation=aggregation,
                        frequency=frequency,
                        categorical_column=selected_time_category,
                    )
                except (ValueError, TypeError, FloatingPointError) as error:
                    st.error(f"Could not analyze this time series: {error}")
                    time_series_results = None

                if (
                    time_series_results
                    and time_series_results.get("status") == "complete"
                ):
                    trend = time_series_results.get("trend", {})
                    numeric_drift = time_series_results.get("numeric_drift", {})
                    seasonality = time_series_results.get("seasonality", {})
                    categorical_drift = time_series_results.get(
                        "categorical_drift"
                    )

                    def scalar_fields(source, names):
                        if not isinstance(source, dict):
                            return {}
                        return {
                            name: source[name]
                            for name in names
                            if name in source
                            and isinstance(
                                source[name],
                                (str, int, float, bool, type(None)),
                            )
                        }

                    time_summary = {
                        "observations": time_series_results["observations"],
                        "frequency": frequency_label,
                        "aggregation": aggregation,
                        "metric": selected_metric,
                        "trend": scalar_fields(
                            trend,
                            (
                                "status",
                                "test",
                                "slope_per_period",
                                "slope_ci_low",
                                "slope_ci_high",
                                "kendall_tau",
                                "p_value",
                                "period_count",
                                "periods_sampled",
                            ),
                        ),
                        "numeric_drift": scalar_fields(
                            numeric_drift,
                            (
                                "status",
                                "test",
                                "p_value",
                                "effect_metric",
                                "effect_size",
                                "early_count",
                                "late_count",
                                "early_median",
                                "late_median",
                                "sampled",
                            ),
                        ),
                        "seasonality": {
                            name: scalar_fields(
                                result,
                                (
                                    "status",
                                    "test",
                                    "p_value",
                                    "effect_metric",
                                    "effect_size",
                                    "group_count",
                                    "observations",
                                ),
                            )
                            for name, result in seasonality.items()
                        }
                        if isinstance(seasonality, dict)
                        else {},
                        "categorical_drift": scalar_fields(
                            categorical_drift,
                            (
                                "status",
                                "test",
                                "p_value",
                                "effect_metric",
                                "effect_size",
                                "early_count",
                                "late_count",
                                "low_expected_cells",
                                "sampled",
                            ),
                        ),
                        "columns": [
                            selected_date,
                            *([measure_column] if measure_column else []),
                            *([selected_time_category] if selected_time_category else []),
                        ],
                    }
                    st.session_state["analysis_time_series_result"] = time_summary
                    st.session_state["analysis_time_series_signature"] = (
                        st.session_state.get("dataset_signature"),
                        selected_date,
                        selected_metric,
                        aggregation,
                        frequency_label,
                        selected_time_category,
                    )

                if time_series_results and time_series_results["status"] == "complete":
                    trend_frame = time_series_results["period_series"]
                    trend_frame = trend_frame.rename(
                        columns={"period": "Period", "value": selected_metric}
                    )
                    rolling_periods = max(
                        2,
                        min(7, max(2, len(trend_frame) // 10)),
                    )
                    trend_frame["Rolling average"] = (
                        trend_frame[selected_metric]
                        .rolling(rolling_periods, min_periods=1)
                        .mean()
                    )
                    figure = px.line(
                        trend_frame,
                        x="Period",
                        y=[selected_metric, "Rolling average"],
                        markers=len(trend_frame) <= 120,
                        title=f"{frequency_label} {aggregation.lower()}: {selected_metric}",
                        template="plotly_dark",
                    )
                    figure.update_layout(hovermode="x unified")
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key="time_series_trend_chart",
                    )
                    st.caption(
                        f"{time_series_results['observations']:,} valid records · "
                        f"{len(trend_frame):,} {frequency_label.lower()} periods · "
                        f"rolling average over {rolling_periods} periods. "
                        "Empty periods remain visible for count series."
                    )

                    st.subheader("Robust trend")
                    trend_summary = time_series_results["trend"]
                    if trend_summary["status"] == "complete":
                        trend_metrics = st.columns(4)
                        trend_metrics[0].metric(
                            "Theil-Sen slope / period",
                            f"{trend_summary['slope_per_period']:.4g}",
                        )
                        trend_metrics[1].metric(
                            "95% slope interval",
                            f"[{trend_summary['slope_ci_low']:.4g}, "
                            f"{trend_summary['slope_ci_high']:.4g}]",
                        )
                        trend_metrics[2].metric(
                            "Kendall's tau",
                            f"{trend_summary['kendall_tau']:.3f}",
                        )
                        trend_metrics[3].metric(
                            "Kendall p-value",
                            f"{trend_summary['p_value']:.3g}",
                        )
                        st.caption(
                            "Theil–Sen estimates a robust per-period slope; Kendall's "
                            "test assesses monotonic association. Serial dependence, "
                            "multiple outcomes, and structural breaks can affect inference."
                        )
                    else:
                        st.info(trend_summary["status"])

                    st.subheader("Calendar seasonality")
                    seasonality_rows = []
                    for season_key, label in (
                        ("day_of_week", "Day of week"),
                        ("month", "Month"),
                    ):
                        season_result = time_series_results["seasonality"][season_key]
                        if season_result["status"] == "complete":
                            seasonality_rows.append({
                                "Calendar grouping": label,
                                "Test": season_result["test"],
                                "Groups": season_result["group_count"],
                                "Observations": season_result["observations"],
                                "Epsilon-squared": season_result["effect_size"],
                                "P-value": season_result["p_value"],
                                "Sampled": season_result.get("sampled", False),
                            })
                    if seasonality_rows:
                        st.dataframe(
                            pd.DataFrame(seasonality_rows),
                            hide_index=True,
                            use_container_width=True,
                        )
                        selected_season = next(
                            (
                                item for item in time_series_results["seasonality"].values()
                                if item["status"] == "complete"
                            ),
                            None,
                        )
                        if selected_season:
                            season_frame = pd.DataFrame(
                                selected_season["group_summary"]
                            )
                            if not season_frame.empty:
                                st.dataframe(
                                    season_frame,
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        st.caption(
                            "Kruskal–Wallis screens whether period values differ across "
                            "calendar groups; epsilon-squared is a descriptive effect "
                            "size. These tests do not adjust for other analyses, and "
                            "serial dependence can make nominal p-values optimistic."
                        )
                    else:
                        st.info(
                            "Not enough repeated periods in calendar groups to test "
                            "seasonality at this time grain."
                        )

                    st.subheader("Early-versus-late drift")
                    drift = time_series_results["numeric_drift"]
                    if drift["status"] == "complete":
                        drift_metrics = st.columns(4)
                        drift_metrics[0].metric(
                            "Early median",
                            f"{drift['early_median']:.4g}",
                        )
                        drift_metrics[1].metric(
                            "Late median",
                            f"{drift['late_median']:.4g}",
                        )
                        drift_metrics[2].metric(
                            "Cliff's delta",
                            f"{drift['effect_size']:.3f}",
                        )
                        drift_metrics[3].metric(
                            "Mann–Whitney p-value",
                            f"{drift['p_value']:.3g}",
                        )
                        st.caption(
                            f"Comparing first third ({drift['early_start']} to "
                            f"{drift['early_end']}) with last third "
                            f"({drift['late_start']} to {drift['late_end']}); "
                            "the middle third is excluded. Cliff's delta ranges from "
                            "-1 to 1. This flags distribution shifts, not their cause. "
                            "Serial dependence is not modeled."
                        )
                        if drift.get("sampled"):
                            st.warning(
                                "A deterministic sample was used for the numeric drift test."
                            )
                    else:
                        st.info(drift["status"])

                    category_drift = time_series_results["categorical_drift"]
                    if category_drift:
                        st.markdown("**Categorical composition drift**")
                        if category_drift["status"] == "complete":
                            category_metrics = st.columns(3)
                            category_metrics[0].metric(
                                "Bias-corrected Cramér's V",
                                f"{category_drift['effect_size']:.3f}",
                            )
                            category_metrics[1].metric(
                                "Chi-square p-value",
                                f"{category_drift['p_value']:.3g}",
                            )
                            category_metrics[2].metric(
                                "Low expected cells",
                                category_drift["low_expected_cells"],
                            )
                            st.dataframe(
                                pd.DataFrame(category_drift["category_distribution"]),
                                hide_index=True,
                                use_container_width=True,
                            )
                            if category_drift["low_expected_cells"]:
                                st.warning(
                                    "Some expected category counts are below five; "
                                    "the chi-square p-value may be unreliable."
                                )
                            if category_drift.get("sampled"):
                                st.warning(
                                    "A deterministic sample was used for the category drift test."
                                )
                            st.caption(
                                "Category drift compares proportions in the first and "
                                "last thirds of the time range; the middle third is "
                                "excluded. This is descriptive and does not identify cause."
                            )
                        else:
                            st.info(category_drift["status"])

                unique_dates = valid_dates.drop_duplicates().sort_values()
                if len(unique_dates) > 1:
                    intervals = (
                        unique_dates.diff()
                        .dropna()
                        .dt.total_seconds()
                        .div(86400)
                        .reset_index(drop=True)
                    )
                    median_gap = float(intervals.median())
                    if median_gap > 0:
                        gap_positions = np.flatnonzero(
                            intervals.to_numpy() > median_gap * 2
                        )
                        gap_rows = [
                            {
                                "Gap starts after": str(unique_dates.iloc[position]),
                                "Next observed date": str(unique_dates.iloc[position + 1]),
                                "Gap (days)": float(intervals.iloc[position]),
                            }
                            for position in gap_positions[:20]
                        ]
                    else:
                        gap_rows = []
                    empty_period_count = 0
                    if (
                        time_series_results
                        and time_series_results["status"] == "complete"
                        and aggregation == "Count rows"
                    ):
                        empty_period_count = int(
                            (trend_frame[selected_metric] == 0).sum()
                        )
                    st.caption(
                        f"{len(unique_dates):,} unique timestamps · "
                        f"median gap {median_gap:.2f} days · "
                        f"{empty_period_count:,} empty {frequency_label.lower()} periods"
                    )
                    if gap_rows:
                        st.markdown("**Potential gaps (>2× median interval)**")
                        st.dataframe(
                            pd.DataFrame(gap_rows),
                            hide_index=True,
                            use_container_width=True,
                        )
        if date_candidates:
            explain_to_user(
                "The time view helps show whether record counts or a chosen "
                "measure change across dates, and whether the pattern differs "
                "by calendar period or between earlier and later records. Gaps "
                "or shifts are clues to check against collection practices and "
                "real-world events; they do not identify a cause by themselves."
            )
        else:
            explain_to_user(
                "A valid date or time field is needed to look for trends, recurring "
                "calendar patterns, or changes over time. None was recognized here."
            )

        st.divider()
        st.subheader("Target-focused analysis")
        st.write(
            "Select an outcome column to inspect its distribution and basic relationships. "
            "This is exploratory and does not establish causation."
        )
        if not column_names:
            st.info("No columns are available for target analysis.")
        else:
            target = st.selectbox(
                "Target / outcome column",
                column_names,
                key="analysis_target_column",
            )
            target_position = column_names.index(target)
            target_series = dataset.iloc[:, target_position]
            target_is_numeric = (
                pd.api.types.is_numeric_dtype(target_series.dtype)
                and not pd.api.types.is_bool_dtype(target_series.dtype)
                and not pd.api.types.is_complex_dtype(target_series.dtype)
            )
            target_left, target_right = st.columns([3, 2])
            with target_left:
                if target_is_numeric:
                    target_values = pd.to_numeric(target_series, errors="coerce")
                    valid_target = target_values[
                        (target_values.notna() & np.isfinite(target_values)).fillna(False)
                    ]
                    if valid_target.empty:
                        st.info("The selected target contains no finite numeric values.")
                    else:
                        target_data = pd.DataFrame({target: valid_target})
                        figure = px.histogram(
                            target_data,
                            x=target,
                            marginal="box",
                            nbins=30,
                            title=f"Target Distribution: {target}",
                            template="plotly_dark",
                        )
                        figure.update_layout(hovermode="closest")
                        st.plotly_chart(
                            figure,
                            use_container_width=True,
                            key="target_numeric_distribution_chart",
                        )

                else:
                    target_counts = target_series.dropna().astype(str).value_counts()
                    if target_counts.empty:
                        st.info("The selected target has no non-missing classes.")
                    else:
                        class_frame = target_counts.head(30).rename_axis(
                            "Class"
                        ).reset_index(name="Records")
                        class_frame["Share (%)"] = (
                            class_frame["Records"] / target_counts.sum() * 100
                        )
                        figure = px.bar(
                            class_frame,
                            x="Class",
                            y="Records",
                            title=f"Class Balance: {target}",
                            template="plotly_dark",
                            hover_data=["Share (%)"],
                        )
                        st.plotly_chart(
                            figure,
                            use_container_width=True,
                            key="target_class_balance_chart",
                        )
                        largest_class_share = float(
                            target_counts.iloc[0] / target_counts.sum()
                        )
                        if largest_class_share >= 0.9:
                            st.warning(
                                f"The largest class represents {largest_class_share:.1%} "
                                "of non-missing target values."
                            )
                        small_classes = target_counts[target_counts < 5]
                        if not small_classes.empty:
                            st.warning(
                                f"{len(small_classes)} class(es) have fewer than five "
                                "examples; stratified validation or training may be unreliable."
                            )
            with target_right:
                st.markdown("**Target summary**")
                st.metric("Non-missing", f"{int(target_series.notna().sum()):,}")
                st.metric("Missing", f"{int(target_series.isna().sum()):,}")
                try:
                    target_cardinality = int(target_series.nunique(dropna=True))
                except (TypeError, ValueError):
                    target_cardinality = int(target_series.dropna().map(repr).nunique())
                st.metric("Unique values", f"{target_cardinality:,}")
                if target_is_numeric:
                    values = pd.to_numeric(target_series, errors="coerce")
                    values = values[(values.notna() & np.isfinite(values)).fillna(False)]
                    st.write(
                        "Likely task: **regression**"
                        if target_cardinality > 20
                        else "Numeric target; confirm whether it is a measure or encoded class."
                    )
                    if not values.empty:
                        st.write(
                            f"Mean {values.mean():.4g} · Median {values.median():.4g}"
                        )
                else:
                    st.write(
                        "Likely task: **classification**"
                        if target_cardinality <= 20
                        else "High-cardinality target; confirm intended modeling task."
                    )
                name_suggests_leakage = bool(
                    re.search(
                        r"(future|post[_\s-]?event|after[_\s-]?outcome|"
                        r"result|label|target|leak)",
                        str(target).casefold(),
                    )
                )
                if name_suggests_leakage:
                    st.warning(
                        "The selected target name suggests an outcome/label field. "
                        "Confirm it is not included among model inputs."
                    )
                leakage_feature_candidates = [
                    column_names[position]
                    for position in range(len(column_names))
                    if position != target_position
                    and re.search(
                        r"(future|post[_\s-]?event|after[_\s-]?outcome|"
                        r"result|target|label|leak)",
                        str(column_names[position]).casefold(),
                    )
                ]
                if leakage_feature_candidates:
                    st.warning(
                        "Potential target-leakage fields by name: "
                        + ", ".join(leakage_feature_candidates)
                        + ". Review their timing and how they were created."
                    )
                if target_is_numeric and target_cardinality <= 20:
                    st.info(
                        "This numeric target has low cardinality and may encode classes. "
                        "Confirm whether it should be treated as classification or regression."
                    )

            if target_is_numeric:
                feature_rows = []
                target_values = pd.to_numeric(target_series, errors="coerce")
                for position, feature_name in enumerate(column_names):
                    feature = dataset.iloc[:, position]
                    if position == target_position:
                        continue
                    if (
                        pd.api.types.is_numeric_dtype(feature.dtype)
                        and not pd.api.types.is_bool_dtype(feature.dtype)
                        and not pd.api.types.is_complex_dtype(feature.dtype)
                    ):
                        feature_values = pd.to_numeric(feature, errors="coerce")
                        pair = pd.DataFrame({
                            "feature": feature_values,
                            "target": target_values,
                        }).replace([np.inf, -np.inf], np.nan).dropna()
                        if len(pair) >= 3:
                            coefficient = pair["feature"].corr(pair["target"])
                            if pd.notna(coefficient):
                                feature_rows.append({
                                    "Feature": feature_name,
                                    "Pearson r": float(coefficient),
                                    "Pair Count": int(len(pair)),
                                })
                if feature_rows:
                    st.markdown("**Numeric feature associations with target**")
                    feature_frame = pd.DataFrame(feature_rows)
                    feature_frame["Absolute r"] = feature_frame["Pearson r"].abs()
                    feature_frame = feature_frame.sort_values(
                        "Absolute r", ascending=False
                    ).drop(columns="Absolute r")
                    if (feature_frame["Pearson r"].abs() >= 0.95).any():
                        st.warning(
                            "A feature is extremely correlated with the target. "
                            "Check for target leakage or derived duplicates."
                        )
                    st.dataframe(
                        feature_frame,
                        hide_index=True,
                        use_container_width=True,
                    )
            else:
                numeric_feature_options = [
                    column_names[position]
                    for position, dtype in enumerate(dataset.dtypes)
                    if position != target_position
                    and pd.api.types.is_numeric_dtype(dtype)
                    and not pd.api.types.is_bool_dtype(dtype)
                    and not pd.api.types.is_complex_dtype(dtype)
                ]
                if numeric_feature_options:
                    feature_name = st.selectbox(
                        "Compare numeric feature across target classes",
                        numeric_feature_options,
                        key="analysis_target_numeric_feature",
                    )
                    comparison = dataset[[target, feature_name]].replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna()
                    if comparison.empty:
                        st.info("No valid feature/target pairs are available.")
                    else:
                        comparison[target] = comparison[target].astype(str)
                        eta_squared, group_summary = numeric_category_summary(
                            comparison[target], comparison[feature_name]
                        )
                        if eta_squared is not None:
                            st.metric("Class effect size (η²)", f"{eta_squared:.3f}")
                            if (group_summary["count"] < 5).any():
                                st.warning(
                                    "Some target classes have fewer than five valid "
                                    "feature values."
                                )
                            st.dataframe(
                                group_summary.rename(columns={
                                    "category": "Target class",
                                    "count": "Count",
                                    "mean": "Mean",
                                    "median": "Median",
                                    "std": "Standard deviation",
                                }),
                                hide_index=True,
                                use_container_width=True,
                            )
                        figure = px.box(
                            comparison,
                            x=target,
                            y=feature_name,
                            points="outliers",
                            title=f"{feature_name} by {target}",
                            template="plotly_dark",
                        )
                        figure.update_layout(hovermode="closest")
                        st.plotly_chart(
                            figure,
                            use_container_width=True,
                            key="target_feature_box_chart",
                        )
                categorical_feature_options = [
                    column_names[position]
                    for position, dtype in enumerate(dataset.dtypes)
                    if position != target_position and is_categorical_dtype(dtype)
                ]
                if categorical_feature_options:
                    categorical_feature = st.selectbox(
                        "Check categorical feature association with target",
                        categorical_feature_options,
                        key="analysis_target_categorical_feature",
                    )
                    association = cramers_v(
                        target_series,
                        dataset[categorical_feature],
                    )
                    if association is not None:
                        st.metric(
                            "Cramér's V with target",
                            f"{association:.3f}",
                        )
                        st.caption("Descriptive category association; not causal or a model score.")
            missing_target = int(target_series.isna().sum())
            missing_target_share = (
                missing_target / len(target_series) if len(target_series) else 0.0
            )
            explain_to_user(
                f"The selected outcome, {target}, has "
                f"{target_series.notna().sum():,} values available and "
                f"{missing_target:,} missing ({missing_target_share:.1%}). The "
                "distribution and feature comparisons help show what outcomes are "
                "common and which fields vary alongside them. These patterns can "
                "guide questions, but do not prove cause or guarantee prediction accuracy."
            )

    with tab7:
        st.markdown('<div id="analysis-privacy"></div>', unsafe_allow_html=True)
        st.header("Context & Privacy")
        business_context = st.text_area(
            "Business context for ADIP",
            key="analysis_business_context",
            max_chars=2000,
            placeholder="Describe the decision, outcome, or audience for this analysis.",
            help="Do not include personal identifiers or confidential details.",
        )
        st.subheader("Column descriptions and units")
        st.write(
            "Add domain context to improve later model guidance. These annotations "
            "are kept in this Streamlit session."
        )
        dictionary_key = (
            f"column_dictionary_editor_"
            f"{st.session_state.get('dataset_signature', 'dataset')[:16]}"
        )
        if "column_dictionary" not in st.session_state:
            st.session_state["column_dictionary"] = {
                name: {
                    "description": "",
                    "unit": "",
                    "sensitive": likely_sensitive_column(
                        name, dataset.iloc[:, position]
                    ),
                }
                for position, name in enumerate(column_names)
            }
        dictionary_rows = [
            {
                "Column": name,
                "Description": st.session_state["column_dictionary"].get(
                    name, {}
                ).get("description", ""),
                "Unit": st.session_state["column_dictionary"].get(
                    name, {}
                ).get("unit", ""),
                "Sensitive / exclude from model profile": bool(
                    st.session_state["column_dictionary"].get(name, {}).get(
                        "sensitive", False
                    )
                ),
            }
            for name in column_names
        ]
        edited_dictionary = st.data_editor(
            pd.DataFrame(dictionary_rows),
            hide_index=True,
            use_container_width=True,
            disabled=["Column"],
            column_config={
                "Description": st.column_config.TextColumn(
                    "Description",
                    help="What does this field represent?",
                ),
                "Unit": st.column_config.TextColumn(
                    "Unit",
                    help="For example: USD, years, kilograms.",
                ),
                "Sensitive / exclude from model profile": st.column_config.CheckboxColumn(
                    "Sensitive / exclude from model profile",
                    help="Sensitive column statistics and values are omitted before profile-based model requests.",
                ),
            },
            key=dictionary_key,
        )
        st.session_state["column_dictionary"] = {
            row["Column"]: {
                "description": row["Description"] or "",
                "unit": row["Unit"] or "",
                "sensitive": bool(row["Sensitive / exclude from model profile"]),
            }
            for _, row in edited_dictionary.iterrows()
        }

        sensitive_columns = {
            name
            for name, entry in st.session_state["column_dictionary"].items()
            if entry.get("sensitive")
        }
        detected_sensitive = [
            column_names[position]
            for position in range(len(column_names))
            if likely_sensitive_column(
                column_names[position], dataset.iloc[:, position]
            )
        ]
        st.subheader("Privacy review")
        if detected_sensitive:
            st.warning(
                "Potential direct identifiers or contact details were detected: "
                + ", ".join(detected_sensitive)
                + ". Review the exclusion checkboxes before requesting model guidance."
            )
        else:
            st.success("No obvious email or phone patterns were detected.")
        if sensitive_columns:
            st.info(
                f"{len(sensitive_columns)} column(s) will be excluded from profile "
                "details sent to model endpoints."
            )
        st.caption(
            "The uploaded dataset is profiled locally by the backend. Cleaning and "
            "reasoning requests and Analysis chat send the profile—not raw rows—to "
            "the configured model provider, along with non-sensitive descriptions and "
            "units you add here. "
            "Profile category examples can contain personal data; mark those columns "
            "sensitive to exclude their profile details."
        )
        explain_to_user(
            "Descriptions and units help people interpret columns consistently. "
            "Mark sensitive fields before asking the assistant for guidance; this "
            "removes their profile details from model requests, but does not remove "
            "them from the uploaded dataset or the local analysis."
        )
    with brief_tab:
        st.markdown('<div id="analysis-brief"></div>', unsafe_allow_html=True)
        render_dynamic_analysis(profile, dataset, business_context)
        st.subheader("Conversational Diagnostics")
        st.write(
            "Ask ADIP to translate profile findings into plain language, explore "
            "business implications, and identify useful follow-up checks. Open the "
            "persistent Ask ADIP panel in the sidebar."
        )
    if show_sidebar_chat:
        with st.sidebar.expander("Ask ADIP", expanded=False):
            st.caption(
                "Conversational diagnostics use the sanitized profile, not raw dataset rows."
            )
            render_analysis_chat(profile, business_context.strip())


def reset_analysis_state_for_dataset(signature: str) -> None:
    if st.session_state.get("dataset_signature") == signature:
        return

    st.session_state["dataset_signature"] = signature
    for key in list(st.session_state):
        if key.startswith((
            "quality_",
            "cleaning_",
            "statistical_screen_",
            "analysis_ts_",
            "readiness_",
            "anomaly_",
            "cohort_",
            "diagnostic_review_",
            "diagnostic_limit_",
            "descriptive_analysis_",
        )):
            st.session_state.pop(key, None)
    for key in (
        "profile",
        "cleaning_result",
        "cleaned_dataset",
        "cleaning_actions_signature",
        "reasoning_result",
        "analysis_chat_history",
        "analysis_chat_input",
        "analysis_chat_privacy_signature",
        "analysis_investigations",
        "analysis_investigations_signature",
        "analysis_investigations_error",
        "post_analysis_report",
        "post_analysis_report_signature",
        "post_analysis_report_error",
        "profile_ai_brief",
        "profile_ai_brief_signature",
        "profile_ai_brief_error",
        "dynamic_analysis_report",
        "dynamic_analysis_report_signature",
        "dynamic_analysis_report_error",
        "dynamic_analysis_results",
        "dynamic_analysis_results_scope",
        "dynamic_analysis_run_errors",
        "analysis_time_series_result",
        "analysis_time_series_signature",
        "business_validation_findings",
        "business_validation_signature",
        "descriptive_analysis_summary",
        "descriptive_analysis_signature",
        "descriptive_analysis_report",
        "descriptive_analysis_report_signature",
        "descriptive_analysis_error",
        "analysis_numeric_column",
        "analysis_numeric_log_scale",
        "analysis_category_column",
        "analysis_date_column",
        "analysis_target_column",
        "analysis_target_numeric_feature",
        "analysis_target_categorical_feature",
        "analysis_preview_mode",
        "relationship_x",
        "relationship_y",
        "relationship_color",
        "analysis_duplicate_keys",
        "category_frequency_column",
        "readiness_report",
        "readiness_signature",
        "anomaly_result",
        "anomaly_signature",
        "cohort_result",
        "cohort_signature",
        "column_dictionary",
        "currency_inferred_columns",
        "year_inferred_columns",
        "hygiene_preview",
        "hygiene_preview_counts",
        "hygiene_preview_signature",
    ):
        st.session_state.pop(key, None)


def render_analysis_upload() -> None:
    import adip_ui

    uploaded_file = st.file_uploader(
        "Drop a CSV here or browse",
        type=["csv"],
        key="analysis_workbench_upload",
        help="The original file is never changed.",
    )
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        signature = hashlib.sha256(file_bytes).hexdigest()
        try:
            dataset, detected_encoding = read_csv_bytes(file_bytes)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            UnicodeError,
            ValueError,
        ) as error:
            st.markdown(
                f'<div class="adip-rec" style="border-color:var(--bd)">'
                f'<b style="color:var(--bd)">Could not read this CSV.</b> '
                f'{escape(str(error))}</div>',
                unsafe_allow_html=True,
            )
            return

        dataset, inferred_currency_columns = coerce_currency_columns(dataset)
        dataset, inferred_year_columns = coerce_year_columns(dataset)
        reset_analysis_state_for_dataset(signature)
        st.session_state["uploaded_dataset"] = dataset
        st.session_state["uploaded_filename"] = uploaded_file.name
        st.session_state["dataset_encoding"] = detected_encoding
        st.session_state["currency_inferred_columns"] = inferred_currency_columns
        st.session_state["year_inferred_columns"] = inferred_year_columns

    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame):
        st.markdown(
            adip_ui.card(
                "Choose a dataset",
                "Drop a CSV here or use the file picker above. The original file is never changed.",
                adip_ui.empty("No dataset loaded."),
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            adip_ui.card(
                "Automatic handling",
                "Applied to a working copy.",
                adip_ui.table(
                    ["Handling"],
                    [[
                        "Empty files and files with no columns are rejected.",
                    ], [
                        "Currency-like values and calendar-year fields are recognized.",
                    ], [
                        "Dataset data is held in session state only.",
                    ]],
                ),
            ),
            unsafe_allow_html=True,
        )
        return

    if dataset.empty or dataset.shape[1] == 0:
        st.markdown(
            adip_ui.empty("The CSV has no rows or columns to profile."),
            unsafe_allow_html=True,
        )
        return

    memory_mb = dataset.memory_usage(index=True, deep=True).sum() / (1024**2)
    duplicate_count = int(dataset.duplicated().sum())
    encoding = st.session_state.get("dataset_encoding", "Unknown")
    file_name = escape(str(st.session_state.get("uploaded_filename", "dataset.csv")))
    check_tiles = "".join(
        (
            adip_ui.tile("Rows", f"{len(dataset):,}"),
            adip_ui.tile("Columns", f"{len(dataset.columns):,}"),
            adip_ui.tile("Memory", f"{memory_mb:.2f} MB"),
            adip_ui.tile("Duplicates", f"{duplicate_count:,}"),
            adip_ui.tile("Encoding", str(encoding)),
        )
    )
    st.markdown(
        adip_ui.card(
            "File check",
            "Detected on load",
            f'<div class="adip-tile"><small>File</small><b>{file_name}</b></div>'
            f"{check_tiles}",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        adip_ui.card(
            "Automatic handling",
            "Applied to a working copy.",
            adip_ui.table(
                ["Handling"],
                [[
                    "Empty files and files with no columns are rejected.",
                ], [
                    "Currency-like values and calendar-year fields are recognized.",
                ], [
                    "Dataset data is held in session state only.",
                ]],
            ),
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        adip_ui.card(
            "First 20 rows",
            f"Showing {min(len(dataset), 20)} of {len(dataset)}",
        ),
        unsafe_allow_html=True,
    )
    st.dataframe(dataset.head(20), hide_index=True, use_container_width=True)

    if st.button(
        "Generate data profile",
        key="workbench_generate_profile",
        type="primary",
    ):
        try:
            rows = json.loads(dataset.to_json(orient="values", date_format="iso"))
            payload = {
                "columns": [str(column) for column in dataset.columns],
                "rows": rows,
            }
            with st.spinner("Generating data profile..."):
                result = post_json("/profile", payload)
            st.session_state["profile"] = result["profile"]
            st.session_state.pop("cleaning_result", None)
            st.session_state.pop("reasoning_result", None)
            st.session_state["analysis_view"] = 1
            st.rerun()
        except requests.RequestException as error:
            st.markdown(
                f'<div class="adip-rec" style="border-color:var(--bd)">'
                f'<b style="color:var(--bd)">Could not reach the backend.</b> '
                f'{escape(str(error))}</div>',
                unsafe_allow_html=True,
            )
        except (KeyError, TypeError, ValueError) as error:
            st.markdown(
                f'<div class="adip-rec" style="border-color:var(--bd)">'
                f'<b style="color:var(--bd)">Could not profile this dataset.</b> '
                f'{escape(str(error))}</div>',
                unsafe_allow_html=True,
            )


def render_classic_analysis() -> None:
    render_analysis_theme()
    render_adip_theme()
    analysis_sections = [
        ("Upload", "analysis-upload"),
        ("Overview & health", "analysis-specific"),
        ("Preview & schema", "analysis-preview"),
        ("Quality & validation", "analysis-quality"),
        ("Hygiene quick fixes", "analysis-hygiene"),
        ("Numeric diagnostics", "analysis-numeric"),
        ("Categorical features", "analysis-categorical"),
        ("Missingness & dynamics", "analysis-missingness"),
        ("Correlation", "analysis-correlation"),
        ("Target screening", "analysis-statistics"),
        ("Conditional relationships", "analysis-conditional"),
        ("Bivariate explorer", "analysis-bivariate"),
        ("Time & target", "analysis-time-target"),
        ("Anomalies", "analysis-anomalies"),
        ("Cohort comparison", "analysis-cohorts"),
        ("Context & privacy", "analysis-privacy"),
        ("Dynamic analysis", "analysis-brief"),
    ]
    numbered_sections = [
        "1  UPLOAD",
        "2  OVERVIEW & HEALTH",
        "3  PREVIEW & SCHEMA",
        "4  QUALITY & VALIDATION",
        "4  HYGIENE QUICK FIXES",
        "5  NUMERIC DIAGNOSTICS",
        "5  CATEGORICAL FEATURES",
        "5  MISSINGNESS & DYNAMICS",
        "5  CORRELATION",
        "6  TARGET SCREENING",
        "6  CONDITIONAL RELATIONS",
        "6  BIVARIATE EXPLORER",
        "6  TIME & TARGET",
        "6  ANOMALIES",
        "6  COHORT COMPARISON",
        "7  CONTEXT & PRIVACY",
        "7  AI PROFILE BRIEF",
    ]
    st.sidebar.markdown(
        '<div style="font-size:1.02rem;font-weight:720;margin:.15rem 0 .8rem;">'
        'ADIP <span style="color:#35d4c0;">/ Analysis</span></div>',
        unsafe_allow_html=True,
    )
    selected_section = st.sidebar.radio(
        "Analysis navigation",
        numbered_sections,
        label_visibility="collapsed",
        key="analysis_sidebar_section",
    )
    section_index = numbered_sections.index(selected_section)
    section_name, section_anchor = analysis_sections[section_index]
    components.html(
        f"""
        <script>
        const anchor = window.parent.document.getElementById("{section_anchor}");
        if (anchor) {{
            anchor.scrollIntoView({{behavior: "smooth", block: "start"}});
        }}
        </script>
        """,
        height=0,
    )
    st.markdown('<div id="analysis-upload"></div>', unsafe_allow_html=True)
    header_left, header_right = st.columns([5, 2])
    with header_left:
        st.markdown(
            """
            <div style="font-size:1.08rem;font-weight:720;margin:.15rem 0 .9rem;">
                ADIP <span style="color:#35d4c0;">/ Analysis</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with header_right:
        action_export, action_chat = st.columns([1, 1])
        with action_export:
            if st.session_state.get("profile"):
                st.download_button(
                    "Export",
                    data=json.dumps(
                        st.session_state["profile"],
                        ensure_ascii=False,
                        indent=2,
                    ).encode("utf-8"),
                    file_name="analysis_profile.json",
                    mime="application/json",
                    use_container_width=True,
                )
        with action_chat:
            if st.button("Show chat", use_container_width=True):
                st.session_state["show_adip_chat"] = not st.session_state.get(
                    "show_adip_chat", False
                )
    st.markdown(
        """
        <style>
        .adip-bottom-nav {
            position: sticky;
            bottom: 0.45rem;
            z-index: 900;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 1.1rem;
            padding-top: 0.6rem;
        }
        .adip-bottom-nav a {
            display: inline-block;
            padding: 0.55rem 0.8rem;
            border: 1px solid #294563;
            border-radius: 7px;
            background: #152840;
            color: #dce7f5;
            text-decoration: none;
            font-size: 0.88rem;
        }
        .adip-bottom-nav a:last-child {
            background: #24cdb8;
            color: #071727;
            border: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="display:flex;justify-content:flex-end;gap:8px;margin-top:-48px;margin-bottom:18px;">'
        '</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Upload a CSV and generate its profile. Review the profile and analysis "
        "results before moving to Post-Analysis Diagnostics."
    )
    uploaded_file = st.file_uploader("Choose a CSV dataset", type=["csv"], key="dataset_upload")
    if uploaded_file is None and "uploaded_dataset" not in st.session_state:
        st.info("Upload a CSV dataset to begin.")
        return

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        signature = hashlib.sha256(file_bytes).hexdigest()
        try:
            dataset, detected_encoding = read_csv_bytes(file_bytes)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            UnicodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read this CSV: {error}")
            return
        dataset, inferred_currency_columns = coerce_currency_columns(dataset)
        dataset, inferred_year_columns = coerce_year_columns(dataset)
        reset_analysis_state_for_dataset(signature)
        st.session_state["uploaded_dataset"] = dataset
        st.session_state["uploaded_filename"] = uploaded_file.name
        st.session_state["dataset_encoding"] = detected_encoding
        st.session_state["currency_inferred_columns"] = inferred_currency_columns
        st.session_state["year_inferred_columns"] = inferred_year_columns
    else:
        dataset = st.session_state["uploaded_dataset"]

    if dataset.empty or dataset.shape[1] == 0:
        st.warning("The CSV has no rows or columns to profile.")
        return
    if "column_dictionary" not in st.session_state:
        profile_names = stable_column_names(dataset.columns)
        st.session_state["column_dictionary"] = {
            name: {
                "description": "",
                "unit": "",
                "sensitive": likely_sensitive_column(
                    name, dataset.iloc[:, position]
                ),
            }
            for position, name in enumerate(profile_names)
        }

    encoding_note = st.session_state.get("dataset_encoding")
    st.caption(
        f"{len(dataset):,} rows × {len(dataset.columns):,} columns"
        + (f" · encoding: {encoding_note}" if encoding_note else "")
    )
    if encoding_note == "latin-1":
        st.warning(
            "This file needed a Latin-1 fallback to decode. Review text columns "
            "for garbled characters; if needed, re-export the CSV as UTF-8."
        )
    st.dataframe(dataset.head(20), use_container_width=True)

    if st.button("Generate data profile", type="primary"):
        try:
            # Values are sent as rows plus a column list to preserve the tabular shape.
            rows = json.loads(dataset.to_json(orient="values", date_format="iso"))
            payload = {"columns": [str(column) for column in dataset.columns], "rows": rows}
            with st.spinner("Profiling the dataset..."):
                result = post_json("/profile", payload)
            st.session_state["profile"] = result["profile"]
            st.session_state.pop("cleaning_result", None)
            st.session_state.pop("reasoning_result", None)
            st.session_state.pop("analysis_chat_history", None)
            st.session_state.pop("analysis_investigations", None)
            st.session_state.pop("analysis_investigations_signature", None)
            st.session_state.pop("analysis_investigations_error", None)
            st.session_state.pop("post_analysis_report", None)
            st.session_state.pop("post_analysis_report_signature", None)
            st.session_state.pop("post_analysis_report_error", None)
            st.session_state.pop("profile_ai_brief", None)
            st.session_state.pop("profile_ai_brief_signature", None)
            st.session_state.pop("profile_ai_brief_error", None)
            st.session_state.pop("descriptive_analysis_summary", None)
            st.session_state.pop("descriptive_analysis_signature", None)
            st.session_state.pop("descriptive_analysis_report", None)
            st.session_state.pop("descriptive_analysis_report_signature", None)
            st.session_state.pop("descriptive_analysis_error", None)
        except requests.RequestException as error:
            st.error(f"Could not reach the backend: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not profile the dataset: {error}")

    if "profile" in st.session_state:
        st.divider()
        render_profile(st.session_state["profile"], dataset)


def render_post_analysis() -> None:
    render_analysis_theme()
    st.header("2. Post-Analysis Diagnostics")
    profile = st.session_state.get("profile")
    if not isinstance(profile, dict):
        st.info("Generate a data profile on the Analysis page before continuing.")
        return

    st.write(
        "Discuss the analysis in depth: what the profile supports, how the findings "
        "could matter to your business, what is uncertain, and what to examine next."
    )
    st.caption(
        "Only the sanitized profile and the optional context below are sent for this "
        "discussion; raw dataset rows are not sent. Avoid private or confidential details."
    )
    sensitive_columns = selected_sensitive_columns()
    if sensitive_columns:
        st.info(
            f"{len(sensitive_columns)} sensitive field(s) will be excluded from "
            "the profile sent for this discussion."
        )
    with st.form("post_analysis_diagnostics_form"):
        business_context = st.text_area(
            "Business context or decision you care about (optional)",
            key="post_analysis_business_context",
            max_chars=2000,
            placeholder=(
                "For example: We want to understand which products are worth "
                "restocking, but we have not tracked supplier lead times."
            ),
            help="Do not include customer names, personal identifiers, or confidential details.",
        )
        submitted = st.form_submit_button(
            "Generate deep analysis discussion",
            type="primary",
        )

    report_signature = (
        st.session_state.get("dataset_signature"),
        business_context.strip(),
        tuple(sorted(sensitive_columns)),
    )
    if submitted:
        try:
            with st.spinner("Connecting the analysis findings to your business context..."):
                report = request_post_analysis_diagnostics(
                    profile,
                    business_context.strip(),
                )
            st.session_state["post_analysis_report"] = report
            st.session_state["post_analysis_report_signature"] = report_signature
            st.session_state.pop("post_analysis_report_error", None)
        except requests.Timeout:
            st.session_state["post_analysis_report_error"] = (
                "The diagnostic discussion took too long. Your profile is saved; "
                "submit again to retry."
            )
        except requests.RequestException as error:
            st.session_state["post_analysis_report_error"] = (
                f"Could not generate the diagnostic discussion: {error}"
            )
        except (KeyError, TypeError, ValueError) as error:
            st.session_state["post_analysis_report_error"] = (
                f"Could not read the diagnostic discussion: {error}"
            )

    report_error = st.session_state.get("post_analysis_report_error")
    if report_error:
        st.error(report_error)
    report = st.session_state.get("post_analysis_report")
    if (
        report
        and st.session_state.get("post_analysis_report_signature")
        == report_signature
    ):
        st.subheader("Overall reading")
        st.info(report["executive_summary"])
        st.caption(
            "Evidence is separated from interpretation. Business implications are "
            "possibilities to validate, not confirmed causes or outcomes."
        )

        st.subheader("What the data shows and what it could mean")
        if not report["findings"]:
            st.info(
                "The profile did not support distinct findings for a deeper discussion. "
                "Add relevant business context or inspect the supporting signals below."
            )
        for index, finding in enumerate(report["findings"], start=1):
            with st.expander(
                f"{finding['priority']} review priority · {finding['title']}",
                expanded=index == 1,
            ):
                st.markdown(f"**Evidence in the profile:** {finding['evidence']}")
                st.markdown(
                    f"**Data interpretation:** {finding['data_interpretation']}"
                )
                st.markdown(
                    f"**Possible business meaning:** {finding['business_interpretation']}"
                )
                st.markdown(
                    f"**Question to validate:** {finding['validation_question']}"
                )

        st.subheader("Recommended next checks")
        for step in report["recommended_next_steps"]:
            st.markdown(
                f"- **{step['priority']} review priority — {step['action']}** "
                f"{step['reason']}"
            )

        st.subheader("Questions to discuss")
        for question in report["questions_to_validate"]:
            st.markdown(f"- {question}")

        st.subheader("What this profile cannot tell us")
        for limitation in report["limitations"]:
            st.markdown(f"- {limitation}")
    elif st.session_state.get("post_analysis_report"):
        st.info("The dataset, business context, or privacy settings changed. Regenerate the discussion.")

    st.divider()
    render_analysis_chat(profile, business_context.strip())
    st.divider()
    with st.expander("Supporting profile signals", expanded=False):
        render_supporting_profile_signals(
            profile,
            st.session_state.get("dataset_signature", "profile"),
        )
    with st.expander("Additional concise investigation questions", expanded=False):
        render_analysis_investigations()


def render_descriptive() -> None:
    render_analysis_theme()
    st.header("Descriptive Analysis")
    dataset = st.session_state.get("uploaded_dataset")
    profile = st.session_state.get("profile")
    if not isinstance(dataset, pd.DataFrame) or not isinstance(profile, dict):
        st.info("Upload a dataset and generate its profile on the Analysis page first.")
        return

    column_names = profile.get("metadata", {}).get("column_names", [])
    if len(column_names) == len(dataset.columns):
        dataset = dataset.copy()
        dataset.columns = column_names
    render_descriptive_analytics(
        dataset,
        profile,
        st.session_state.get("dataset_signature", "dataset"),
        selected_sensitive_columns(),
        st.session_state.get("column_dictionary", {}),
        request_descriptive_narrative,
    )


def profile_cleaning_dataset(dataset: pd.DataFrame) -> dict:
    rows = json.loads(dataset.to_json(orient="values", date_format="iso"))
    result = post_json(
        "/profile",
        {
            "columns": [str(column) for column in dataset.columns],
            "rows": rows,
        },
    )
    return result["profile"]


def render_cleaning_stages(dataset: pd.DataFrame) -> pd.DataFrame:
    """Render the snapshot and first reviewable cleaning stage."""
    signature = st.session_state.get("dataset_signature", "current-dataset")
    if st.session_state.get("cleaning_workflow_signature") != signature:
        original = dataset.copy(deep=True)
        working_copy = dataset.copy(deep=True)
        st.session_state["cleaning_workflow_signature"] = signature
        st.session_state["cleaning_baseline"] = build_baseline_report(original)
        st.session_state["cleaning_versions"] = [
            {"number": 0, "stage": "Original", "data": original},
            {"number": 1, "stage": "Stage 0 working copy", "data": working_copy},
        ]
        st.session_state["cleaning_log"] = []
        st.session_state.pop("cleaning_current_profile", None)
        st.session_state.pop("cleaning_profile_error", None)
        st.session_state.pop("cleaning_stage1_skipped", None)
        st.session_state.pop("cleaning_stage1_preview", None)
        st.session_state.pop("cleaning_stage1_preview_counts", None)
        st.session_state.pop("cleaning_stage1_preview_signature", None)

    versions = st.session_state["cleaning_versions"]
    current_version = versions[-1]
    current = current_version["data"]
    baseline = st.session_state["cleaning_baseline"]

    st.subheader("Staged cleaning")
    stage_columns = st.columns(8)
    st.caption(
        "Stages 0–1 are available in this workflow. Later stages remain in the "
        "existing cleaning controls below and are not yet part of this version log."
    )

    st.markdown("**Stage 0 · Snapshot and baseline**")
    baseline_columns = st.columns(5)
    baseline_columns[0].metric("Rows", f"{baseline['row_count']:,}")
    baseline_columns[1].metric("Columns", f"{baseline['column_count']:,}")
    baseline_columns[2].metric("Missing cells", f"{baseline['missing_cells']:,}")
    baseline_columns[3].metric(
        "Missingness", f"{baseline['missing_percentage']:.1f}%"
    )
    baseline_columns[4].metric("Exact duplicates", f"{baseline['duplicate_rows']:,}")
    st.caption(
        "Version 0 is an untouched in-memory snapshot; Version 1 is its separate "
        "working copy. Your uploaded file is never overwritten."
    )

    st.markdown("**Stage 1 · Structural and format cleanup**")
    issues = detect_stage1_issues(current)
    action_details = [
        (
            "standardize_column_names",
            "Standardize column names",
            issues["standardize_column_names"],
            "Names are converted to lowercase_with_underscores; collisions get a "
            "stable numeric suffix.",
            "Keep the original names if they carry meaning that this style would lose.",
        ),
        (
            "trim_whitespace",
            "Trim surrounding whitespace in text cells",
            issues["trim_whitespace"],
            "Only leading and trailing spaces on string values are removed.",
            "Keep spaces when they are meaningful within the source field.",
        ),
        (
            "remove_empty_rows",
            "Remove fully empty rows",
            issues["remove_empty_rows"],
            "Rows containing no values are removed.",
            "Keep them if blank rows are meaningful separators in your source.",
        ),
        (
            "remove_empty_columns",
            "Remove fully empty columns",
            issues["remove_empty_columns"],
            "Columns containing no values are removed.",
            "Keep them if they are placeholders for data you plan to add.",
        ),
        (
            "remove_repeated_headers",
            "Remove repeated header rows",
            len(issues["remove_repeated_headers"]),
            "Rows whose values match the current column labels are removed.",
            "Inspect candidate rows if a record could legitimately contain these values.",
        ),
        (
            "remove_total_rows",
            "Remove obvious total rows",
            len(issues["remove_total_rows"]),
            "Rows beginning with Total, Subtotal, or Grand Total are removed.",
            "Keep them if totals are valid records rather than spreadsheet summaries.",
        ),
    ]
    stage1_skipped = st.session_state.get("cleaning_stage1_skipped", False)
    for index, column in enumerate(stage_columns):
        if index == 0:
            column.success("0 · Snapshot")
        elif index == 1 and (stage1_skipped or not any(
            count for _, _, count, _, _ in action_details
        )):
            column.success("1 · Complete")
        elif index == 1:
            column.info("1 · Structure")
        else:
            column.caption(f"{index} · Later")
    if not any(count for _, _, count, _, _ in action_details):
        st.success("No Stage 1 issues were detected; this stage can be skipped.")
    elif stage1_skipped:
        st.info("Stage 1 was skipped. No changes were made to this version.")
    if issues["standardize_column_names"]:
        st.dataframe(
            pd.DataFrame(
                {
                    "Current name": [str(name) for name in current.columns],
                    "Suggested name": issues["standardized_names"],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    with st.form(f"cleaning_stage1_approval_{current_version['number']}"):
        for action, title, count, reason, alternative in action_details:
            st.checkbox(
                f"{title} ({count:,} candidate(s))",
                key=f"cleaning_stage1_{current_version['number']}_{action}",
                disabled=count == 0 or stage1_skipped,
            )
            st.caption(f"Why: {reason} Alternative: {alternative}")
        st.info(
            "Encoding damage cannot be reliably identified from the already parsed "
            "table, so this version does not propose an automatic encoding repair."
        )
        preview_stage1 = st.form_submit_button(
            "Preview selected Stage 1 fixes",
            type="primary",
            disabled=stage1_skipped
            or not any(count for _, _, count, _, _ in action_details),
        )
        skip_stage1 = st.form_submit_button(
            "Skip Stage 1",
            disabled=stage1_skipped,
        )
        apply_stage1 = st.form_submit_button(
            "Approve and apply preview",
            disabled=stage1_skipped
            or not st.session_state.get("cleaning_stage1_preview_signature"),
        )

    if skip_stage1:
        st.session_state["cleaning_stage1_skipped"] = True
        for _, title, count, _, _ in action_details:
            if count:
                st.session_state["cleaning_log"].append({
                    "Version": current_version["number"],
                    "Stage": "Stage 1",
                    "Issue / action": title,
                    "Decision": "Skipped by user",
                    "Rows / cells affected": 0,
                })
        st.rerun()

    approved_actions = {
        action
        for action, _, count, _, _ in action_details
        if count
        and st.session_state.get(
            f"cleaning_stage1_{current_version['number']}_{action}",
            False,
        )
    }
    preview_signature = (
        current_version["number"],
        tuple(sorted(approved_actions)),
    )
    if preview_stage1:
        if not approved_actions:
            st.warning("Select at least one fix to preview.")
        else:
            try:
                preview, preview_counts = apply_stage1_actions(
                    current, approved_actions
                )
                st.session_state["cleaning_stage1_preview"] = preview
                st.session_state["cleaning_stage1_preview_counts"] = preview_counts
                st.session_state["cleaning_stage1_preview_signature"] = (
                    current_version["number"],
                    tuple(sorted(approved_actions)),
                )
            except (TypeError, ValueError) as error:
                st.error(f"Could not preview the selected Stage 1 fixes: {error}")

    if apply_stage1:
        if (
            st.session_state.get("cleaning_stage1_preview_signature")
            != preview_signature
        ):
            st.warning("The selected fixes changed. Preview them again before applying.")
        else:
            preview = st.session_state["cleaning_stage1_preview"]
            preview_counts = st.session_state["cleaning_stage1_preview_counts"]
            applied = [
                (action, title, preview_counts[action])
                for action, title, _, _, _ in action_details
                if action in approved_actions and preview_counts[action] > 0
            ]
            if not applied:
                st.info("The approved fixes do not change any values.")
            else:
                version_number = current_version["number"] + 1
                versions.append({
                    "number": version_number,
                    "stage": "Stage 1",
                    "data": preview,
                })
                for action, title, affected in applied:
                    st.session_state["cleaning_log"].append({
                        "Version": version_number,
                        "Stage": "Stage 1",
                        "Issue / action": title,
                        "Decision": "Approved and applied",
                        "Rows / cells affected": affected,
                    })
                st.session_state["cleaning_versions"] = versions
                try:
                    st.session_state["cleaning_current_profile"] = (
                        profile_cleaning_dataset(preview)
                    )
                    st.session_state.pop("cleaning_profile_error", None)
                except requests.RequestException as error:
                    st.session_state["cleaning_profile_error"] = (
                        f"Stage 1 was saved as Version {version_number}, but its "
                        f"profile could not be refreshed: {error}"
                    )
                except (KeyError, TypeError, ValueError) as error:
                    st.session_state["cleaning_profile_error"] = (
                        f"Stage 1 was saved as Version {version_number}, but the "
                        f"refreshed profile was invalid: {error}"
                    )
                st.rerun()

    if (
        not stage1_skipped
        and st.session_state.get("cleaning_stage1_preview_signature")
        == preview_signature
    ):
        preview = st.session_state["cleaning_stage1_preview"]
        preview_counts = st.session_state["cleaning_stage1_preview_counts"]
        st.markdown("**Review the proposed changes before applying them**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Approved suggestion": title,
                        "Cells / rows affected": preview_counts[action],
                    }
                    for action, title, _, _, _ in action_details
                    if action in approved_actions
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        before_column, after_column = st.columns(2)
        with before_column:
            st.caption("Before")
            st.dataframe(current.head(20), hide_index=True, use_container_width=True)
        with after_column:
            st.caption("After")
            st.dataframe(preview.head(20), hide_index=True, use_container_width=True)
    profile_error = st.session_state.get("cleaning_profile_error")
    if profile_error:
        st.warning(profile_error)
    elif st.session_state.get("cleaning_current_profile"):
        st.caption("The current working copy has been re-profiled after Stage 1.")

    st.markdown("**Versions and approved changes**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Version": version["number"],
                    "Stage": version["stage"],
                    "Rows": len(version["data"]),
                    "Columns": len(version["data"].columns),
                }
                for version in versions
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    version_numbers = [version["number"] for version in versions[:-1]]
    restore_number = st.selectbox(
        "Restore a prior version as a new working copy",
        version_numbers,
        format_func=lambda number: (
            f"Version {number}: "
            + next(
                version["stage"]
                for version in versions
                if version["number"] == number
            )
        ),
        key=f"cleaning_restore_version_{current_version['number']}",
    )
    if st.button(
        "Restore selected version",
        key=f"restore_cleaning_version_{current_version['number']}",
    ):
        restored = next(
            version["data"]
            for version in versions
            if version["number"] == restore_number
        ).copy(deep=True)
        version_number = current_version["number"] + 1
        versions.append({
            "number": version_number,
            "stage": f"Rollback to Version {restore_number}",
            "data": restored,
        })
        st.session_state["cleaning_versions"] = versions
        st.session_state.pop("cleaning_stage1_skipped", None)
        st.session_state.pop("cleaning_stage1_preview", None)
        st.session_state.pop("cleaning_stage1_preview_counts", None)
        st.session_state.pop("cleaning_stage1_preview_signature", None)
        st.session_state["cleaning_log"].append({
            "Version": version_number,
            "Stage": "Rollback",
            "Issue / action": f"Restore Version {restore_number}",
            "Decision": "Approved and applied",
            "Rows / cells affected": f"Restored Version {restore_number}",
        })
        try:
            st.session_state["cleaning_current_profile"] = (
                profile_cleaning_dataset(restored)
            )
            st.session_state.pop("cleaning_profile_error", None)
        except requests.RequestException as error:
            st.session_state["cleaning_profile_error"] = (
                f"Version {version_number} was restored, but its profile could "
                f"not be refreshed: {error}"
            )
        except (KeyError, TypeError, ValueError) as error:
            st.session_state["cleaning_profile_error"] = (
                f"Version {version_number} was restored, but the refreshed profile "
                f"was invalid: {error}"
            )
        st.rerun()
    if st.session_state["cleaning_log"]:
        st.dataframe(
            pd.DataFrame(st.session_state["cleaning_log"]),
            hide_index=True,
            use_container_width=True,
        )
    return current


def _render_legacy_cleaning() -> None:
    st.header("3. Cleaning")
    st.write(
        "Use findings from Analysis and Post-Analysis Diagnostics to choose "
        "explicit cleaning actions. "
        "The uploaded dataset stays unchanged; changes are made to a separate copy."
    )
    profile = st.session_state.get("profile")
    dataset = st.session_state.get("uploaded_dataset")
    if profile is None or dataset is None:
        st.info("Upload a dataset and generate its profile on the Analysis page first.")
        return

    dataset = render_cleaning_stages(dataset)
    profile = st.session_state.get("cleaning_current_profile", profile)

    quality = profile.get("data_quality", {})
    findings = quality.get("quality_findings", [])
    st.subheader("Findings from Analysis")
    if findings:
        findings_frame = pd.DataFrame(findings).rename(columns={
            "dimension": "Dimension",
            "rule": "Rule",
            "severity": "Severity",
            "column": "Column",
            "affected_count": "Affected rows",
            "affected_percentage": "Affected (%)",
            "summary": "Finding",
            "recommendation": "Suggested review",
        })
        shown_columns = [
            column for column in (
                "Severity", "Dimension", "Rule", "Column", "Affected rows",
                "Affected (%)", "Finding", "Suggested review",
            )
            if column in findings_frame
        ]
        st.dataframe(
            findings_frame[shown_columns],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Analysis did not report any profile-based data-quality findings.")

    empty_row_count = int(dataset.isna().all(axis=1).sum())
    empty_column_count = int(dataset.isna().all(axis=0).sum())
    whitespace_columns = [
        column
        for column in dataset.columns
        if dataset[column].map(
            lambda value: isinstance(value, str) and value != value.strip()
        ).any()
    ]
    non_finite_columns = []
    for column in dataset.columns:
        numeric_values = pd.to_numeric(dataset[column], errors="coerce")
        if (numeric_values.notna() & ~np.isfinite(numeric_values)).any():
            non_finite_columns.append(column)
    non_finite_columns.extend([
        finding.get("column")
        for finding in findings
        if finding.get("rule") == "non_finite_numeric"
        and finding.get("column") in dataset.columns
    ])
    non_finite_columns = list(dict.fromkeys(non_finite_columns))
    missing_columns = [
        column for column in dataset.columns if dataset[column].isna().any()
    ]

    st.subheader("Choose cleaning actions")
    st.caption(
        "Only select changes supported by your understanding of the data. "
        "Missing values and duplicate records are preserved unless you choose otherwise."
    )
    trim_columns = st.multiselect(
        "Trim leading/trailing spaces in flagged text columns",
        whitespace_columns,
        help="Whitespace is removed from string values only; non-string values are unchanged.",
        key="cleaning_trim_columns",
    )
    replace_non_finite_columns = st.multiselect(
        "Replace infinite numeric values with missing values",
        non_finite_columns,
        help="This replaces positive or negative infinity with a missing value; choose how to handle it below.",
        key="cleaning_non_finite_columns",
    )
    remove_empty_rows = st.checkbox(
        f"Remove completely empty rows ({empty_row_count:,})",
        value=False,
        key="cleaning_empty_rows",
        disabled=empty_row_count == 0,
    )
    remove_empty_columns = st.checkbox(
        f"Remove completely empty columns ({empty_column_count:,})",
        value=False,
        key="cleaning_empty_columns",
        disabled=empty_column_count == 0,
    )
    duplicate_count = int(dataset.duplicated().sum())
    remove_duplicate_rows = st.checkbox(
        f"Remove exact duplicate rows after selected actions (currently {duplicate_count:,})",
        value=False,
        key="cleaning_duplicate_rows",
        help="Only remove these when repeated records are not meaningful.",
    )

    missing_actions = {}
    missing_fill_values = {}
    actionable_missing_columns = []
    for column in dict.fromkeys(missing_columns + replace_non_finite_columns):
        missing_mask = dataset[column].isna()
        if column in replace_non_finite_columns:
            numeric = pd.to_numeric(dataset[column], errors="coerce")
            missing_mask = missing_mask | (
                numeric.notna() & ~np.isfinite(numeric)
            )
        if not (remove_empty_columns and missing_mask.all()):
            actionable_missing_columns.append(column)
    if actionable_missing_columns:
        st.markdown("**Missing values by column**")
        for position, column in enumerate(actionable_missing_columns):
            missing_count = int(dataset[column].isna().sum())
            if column in replace_non_finite_columns:
                numeric = pd.to_numeric(dataset[column], errors="coerce")
                missing_count += int(
                    (numeric.notna() & ~np.isfinite(numeric)).sum()
                )
            action = st.selectbox(
                f"{column}: {missing_count:,} missing value(s)",
                ["Keep", "Drop rows", "Fill"],
                key=f"cleaning_missing_action_{position}",
            )
            missing_actions[column] = action
            if action == "Fill":
                missing_fill_values[column] = st.text_input(
                    f"Value to use for {column}",
                    key=f"cleaning_missing_fill_{position}",
                )
    elif not missing_columns:
        st.success("The analyzed dataset has no missing values.")

    action_signature = (
        st.session_state.get("dataset_signature"),
        tuple(trim_columns),
        tuple(replace_non_finite_columns),
        remove_empty_rows,
        remove_empty_columns,
        remove_duplicate_rows,
        tuple(sorted(missing_actions.items())),
        tuple(sorted(missing_fill_values.items())),
    )
    if st.button("Create cleaned copy", type="primary", key="create_cleaned_copy"):
        try:
            cleaned, counts = apply_cleaning_actions(
                dataset,
                trim_columns=trim_columns,
                replace_non_finite_columns=replace_non_finite_columns,
                remove_empty_rows=remove_empty_rows,
                remove_empty_columns=remove_empty_columns,
                remove_duplicate_rows=remove_duplicate_rows,
                missing_actions=missing_actions,
                missing_fill_values=missing_fill_values,
            )
            st.session_state["cleaned_dataset"] = cleaned
            st.session_state["cleaning_counts"] = counts
            st.session_state["cleaning_actions_signature"] = action_signature
        except ValueError as error:
            st.error(f"Could not create the cleaned copy: {error}")

    if st.session_state.get("cleaning_actions_signature") == action_signature:
        cleaned = st.session_state["cleaned_dataset"]
        counts = st.session_state["cleaning_counts"]
        st.subheader("Review the cleaned copy")
        st.write(
            f"Original: **{len(dataset):,} rows × {len(dataset.columns):,} columns** · "
            f"Cleaned: **{len(cleaned):,} rows × {len(cleaned.columns):,} columns**"
        )
        changes = {
            "Trimmed string values": counts["trimmed_values"],
            "Infinite values changed to missing": counts["replaced_non_finite_values"],
            "Empty rows removed": counts["removed_empty_rows"],
            "Empty columns removed": counts["removed_empty_columns"],
            "Exact duplicate rows removed": counts["removed_duplicate_rows"],
            "Rows removed for missing values": counts["removed_missing_rows"],
            "Missing values filled": counts["filled_missing_values"],
        }
        st.dataframe(
            pd.DataFrame(
                [{"Change": name, "Values / rows affected": count}
                 for name, count in changes.items()]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.dataframe(cleaned.head(100), hide_index=True, use_container_width=True)
        st.download_button(
            "Download cleaned copy (CSV)",
            cleaned.to_csv(index=False).encode("utf-8-sig"),
            file_name="cleaned_data.csv",
            mime="text/csv",
            key="download_cleaned_copy",
        )
        st.info(
            "This is a separate working copy; the original upload and Analysis "
            "dataset are unchanged."
        )

    sensitive_columns = selected_sensitive_columns()
    with st.expander("Optional AI cleaning recommendations"):
        st.write(
            "AI output is advisory only. Review it against the findings and your "
            "data rules; suggested code is never executed."
        )
        if sensitive_columns:
            st.info(
                f"{len(sensitive_columns)} sensitive column(s) are excluded from "
                "the profile sent for recommendations."
            )
        if st.button("Generate cleaning recommendations", key="generate_cleaning_recommendations"):
            try:
                with st.spinner("Asking the model to review the data profile..."):
                    result = post_json(
                        "/cleaning-recommendations",
                        {
                            "profile": profile_for_model(
                                profile,
                                sensitive_columns,
                            )
                        },
                    )
                st.session_state["cleaning_result"] = result
            except requests.RequestException as error:
                st.error(f"Could not get cleaning recommendations: {error}")
            except (KeyError, TypeError, ValueError) as error:
                st.error(f"Could not read cleaning recommendations: {error}")

        result = st.session_state.get("cleaning_result")
        if result:
            st.write(result.get("cleaning_proposals", "No explanation was returned."))
            code = result.get("cleaning_code")
            if code:
                st.code(code, language="python")


def _cleaning_reproducible_script(actions: list[dict]) -> str:
    actions_json = json.dumps(actions, ensure_ascii=False, indent=2)
    return f'''import json
from pathlib import Path
import pandas as pd
from cleaning import apply_reviewed_action

source = Path("source_data.csv")
dataset = pd.read_csv(source)
approved_actions = {actions_json}

for item in approved_actions:
    dataset, impact = apply_reviewed_action(
        dataset, item["action"], item["parameters"]
    )
    print(item["stage"], item["title"], impact)

dataset.to_csv("cleaned_data.csv", index=False, encoding="utf-8-sig")
'''


def _modeling_preparation_code(
    target: str,
    task: str,
    scale: str,
    test_share: float,
) -> str:
    unsupervised = task == "Unsupervised"
    estimator = (
        "KMeans(n_clusters=3, random_state=42, n_init='auto')"
        if unsupervised
        else "RandomForestClassifier(class_weight='balanced', random_state=42)"
        if task == "Classification"
        else "RandomForestRegressor(random_state=42)"
    )
    scaling_step = (
        'numeric_steps.append(("scale", StandardScaler()))'
        if scale == "Standardize numeric features"
        else 'numeric_steps.append(("scale", MinMaxScaler()))'
        if scale == "Scale numeric features to 0–1"
        else ""
    )
    scaling_code = f"if {scale != 'Do not scale'}:\n    {scaling_step}" if scaling_step else ""
    split_code = (
        f'''X = data
X_train, X_test = train_test_split(
    X, test_size={test_share:.3f}, random_state=42,
)
X_train, X_validation = train_test_split(
    X_train, test_size=0.1875, random_state=42,
)'''
        if unsupervised
        else f'''target = {target!r}
X = data.drop(columns=[target])
y = data[target]

# Split first so imputers, encoders, and scalers learn from training rows only.
stratify = (
    y if {task == "Classification"} and y.value_counts().min() >= 3 else None
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={test_share:.3f}, random_state=42, stratify=stratify,
)
X_train, X_validation, y_train, y_validation = train_test_split(
    X_train, y_train, test_size=0.1875, random_state=42,
    stratify=y_train if stratify is not None else None,
)'''
    )
    fit_code = (
        "model.fit(X_train)"
        if unsupervised
        else "model.fit(X_train, y_train)"
    )
    return f'''# Fit preprocessing only after splitting raw features.
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

data = pd.read_csv("cleaned_data.csv")
{split_code}
numeric_columns = X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(exclude="number").columns

numeric_steps = [("impute", SimpleImputer(strategy="median"))]
{scaling_code}
numeric_pipeline = Pipeline(numeric_steps)
categorical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("estimator", {estimator}),
])
{fit_code}
print("Holdout rows:", len(X_test))
'''


def _cleaning_action_parameters(
    stage: int,
    issue: dict,
) -> tuple[str | None, dict]:
    """Render the user choices for a selected issue and return their parameters."""
    action = issue["action"]
    params = {}
    if action in {
        "convert_numeric", "convert_date", "convert_boolean",
        "convert_units", "normalize_categories", "map_category", "drop_key_duplicates",
        "treat_missing", "review_outliers", "replace_out_of_bounds_with_missing",
    }:
        params["column"] = issue.get("column", "")
    if action in {"convert_numeric", "convert_date", "convert_boolean"}:
        if action == "convert_date" and issue.get("ambiguous"):
            params["dayfirst"] = st.radio(
                "Date order",
                [False, True],
                format_func=lambda value: (
                    "Month first (MM/DD/YYYY)" if not value
                    else "Day first (DD/MM/YYYY)"
                ),
                horizontal=True,
                key=f"cleaning_dayfirst_{issue['id']}",
            )
        if issue.get("failed_count", 0):
            st.caption(
                f"{issue['failed_count']:,} value(s) failed the initial parse. "
                "They will be shown in the preview and preserved unless you choose "
                "to convert them to missing."
            )
        invalid_policy = st.selectbox(
            "Values that do not convert",
            ["Preserve original value", "Set to missing"],
            key=f"cleaning_invalid_policy_{issue['id']}",
        )
        params["invalid_policy"] = (
            "missing" if invalid_policy == "Set to missing" else "preserve"
        )
    elif action == "normalize_categories":
        mode = st.selectbox(
            "Standardize labels",
            ["Trim spaces only", "Lowercase", "Title case"],
            key=f"cleaning_category_mode_{issue['id']}",
        )
        params["mode"] = {
            "Trim spaces only": "trim",
            "Lowercase": "lower",
            "Title case": "title",
        }[mode]
    elif action == "convert_units":
        units = issue["units"]
        target_unit = st.selectbox(
            "Convert all values to",
            units,
            key=f"cleaning_target_unit_{issue['id']}",
        )
        factors = {target_unit: 1.0}
        for unit in units:
            if unit == target_unit:
                continue
            factor = st.text_input(
                f"One {unit} equals how many {target_unit}?",
                key=f"cleaning_unit_factor_{issue['id']}_{unit}",
            )
            try:
                factors[unit] = float(factor)
            except ValueError:
                factors[unit] = 0.0
        params["target_unit"] = target_unit
        params["factors"] = factors
        invalid_policy = st.selectbox(
            "Unrecognized unit values",
            ["Preserve original value", "Set to missing"],
            key=f"cleaning_unit_invalid_{issue['id']}",
        )
        params["invalid_policy"] = (
            "missing" if invalid_policy == "Set to missing" else "preserve"
        )
    elif action == "map_category":
        params["source"] = issue["source"]
        params["target"] = st.text_input(
            f"Replace {issue['source']!r} with",
            value=issue["target"],
            key=f"cleaning_category_target_{issue['id']}",
        )
    elif action == "drop_key_duplicates":
        params["keep"] = st.radio(
            "Keep which record?",
            ["first", "last"],
            horizontal=True,
            key=f"cleaning_duplicate_keep_{issue['id']}",
        )
    elif action == "treat_missing":
        strategy = st.selectbox(
            "Treatment strategy",
            [
                "Leave missing",
                "Median",
                "Mean",
                "Most frequent",
                "Use Unknown",
                "Forward fill",
                "Interpolate",
                "Drop rows",
                "Drop column",
                "Use a value I enter",
            ],
            key=f"cleaning_missing_strategy_{issue['id']}",
        )
        params["strategy"] = strategy
        if strategy == "Use a value I enter":
            params["value"] = st.text_input(
                f"Fill value for {issue['column']}",
                key=f"cleaning_missing_value_{issue['id']}",
            )
        if strategy in {
            "Median", "Mean", "Most frequent", "Use Unknown",
            "Forward fill", "Interpolate", "Use a value I enter",
        }:
            params["add_missing_flag"] = st.checkbox(
                "Add a flag column to mark originally missing rows",
                key=f"cleaning_missing_flag_{issue['id']}",
            )
    elif action == "drop_mostly_missing_rows":
        params["threshold"] = st.slider(
            "Drop rows at or above this missing share",
            min_value=0.5,
            max_value=1.0,
            value=0.6,
            step=0.05,
            key="cleaning_missing_row_threshold",
        )
    elif action == "review_outliers":
        params["strategy"] = st.selectbox(
            "Treatment for unusual values",
            ["Flag only", "Cap to IQR limits", "Remove rows"],
            key=f"cleaning_outlier_strategy_{issue['id']}",
        )
        params["iqr_multiplier"] = st.number_input(
            "IQR multiplier",
            min_value=0.5,
            max_value=5.0,
            value=1.5,
            step=0.25,
            key=f"cleaning_iqr_{issue['id']}",
        )
    elif action == "replace_out_of_bounds_with_missing":
        lower = st.number_input(
            "Minimum allowed value",
            value=float(issue.get("lower", 0)),
            key=f"cleaning_bound_lower_{issue['id']}",
        )
        use_upper = st.checkbox(
            "Set an upper limit",
            value=issue.get("upper") is not None,
            key=f"cleaning_bound_use_upper_{issue['id']}",
        )
        params["lower"] = lower
        if use_upper:
            params["upper"] = st.number_input(
                "Maximum allowed value",
                value=float(issue.get("upper", 100)),
                key=f"cleaning_bound_upper_{issue['id']}",
            )
    return action, params


def render_cleaning() -> None:
    render_adip_theme()
    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame) or not isinstance(
        st.session_state.get("profile"), dict
    ):
        st.header("ADIP / Clean")
        st.info("Upload a dataset and generate its profile on the Analysis page first.")
        return

    signature = st.session_state.get("dataset_signature", "current-dataset")
    if st.session_state.get("cleaning_workflow_signature") != signature:
        original = dataset.copy(deep=True)
        st.session_state["cleaning_workflow_signature"] = signature
        st.session_state["cleaning_versions"] = [
            {"number": 0, "stage": "Original", "data": original.copy(deep=True)},
            {"number": 1, "stage": "Working copy", "data": original.copy(deep=True)},
        ]
        st.session_state["cleaning_log"] = []
        st.session_state["cleaning_stage_done"] = {0: True}
        st.session_state["cleaning_stage_skipped_issues"] = []
        st.session_state["cleaning_approved_actions"] = []
        st.session_state["cleaning_stage"] = 1
        st.session_state["cleaning_quality_baseline"] = quality_metrics(original)
        st.session_state.pop("cleaning_modeling_script", None)
        st.session_state.pop("cleaning_pending_preview", None)

    stage_titles = [
        "Snapshot",
        "Structure and format",
        "Data types",
        "Consistency",
        "Duplicates",
        "Missing values",
        "Outliers",
        "Modeling prep",
        "Compare",
    ]
    stage_risks = [
        "none", "very low", "low", "low to medium", "medium",
        "medium to high", "high", "medium", "summary",
    ]
    versions = st.session_state["cleaning_versions"]
    current_version = versions[-1]
    current = current_version["data"]
    baseline = versions[0]["data"]
    active_stage = int(st.session_state.get("cleaning_stage", 1))
    done = st.session_state["cleaning_stage_done"]
    skipped_issues = set(st.session_state["cleaning_stage_skipped_issues"])

    st.markdown(
        """
        <style>
        :root {
            --adip-bg: #f3f2f1;
            --adip-panel: #ffffff;
            --adip-panel-soft: #faf9f8;
            --adip-border: #d6d5d4;
            --adip-text: #252423;
            --adip-muted: #605e5c;
            --adip-teal: #f2c811;
        }
        [data-testid="stAppViewContainer"] { background: var(--adip-bg); color: var(--adip-text); }
        [data-testid="stHeader"] { background: rgba(243,242,241,.96); }
        [data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--adip-border); }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1680px; padding: 1rem 1.25rem 2rem;
        }
        [data-testid="stMetric"] {
            background: #fff; border: 1px solid var(--adip-border); border-radius: 5px;
            padding: .7rem .9rem;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #605e5c !important; }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #252423 !important; }
        [data-testid="stDataFrame"] { background: #fff; border: 1px solid var(--adip-border); border-radius: 5px; }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
            background: #fff; border-color: var(--adip-border); color: #252423;
        }
        [data-testid="stTabs"] button[aria-selected="true"] { border-bottom-color: #f2c811; }
        [data-testid="stExpander"] { background: #fff; border: 1px solid var(--adip-border); border-radius: 5px; }
        div.stButton > button {
            background: #fff; border: 1px solid var(--adip-border); border-radius: 4px; color: #252423;
        }
        div.stButton > button:hover { border-color: #0f6cbd; color: #0f6cbd; }
        div.stButton > button[kind="primary"] { background: #0f6cbd; color: #fff; border: 0; }
        div.stButton > button[kind="primary"]:hover { background: #115ea3; color: #fff; }
        .clean-card {
            background: #fff; border: 1px solid var(--adip-border); border-radius: 5px;
            padding: 12px 15px; margin: 5px 0; color: #252423;
        }
        .clean-muted { color: #605e5c; }
        .clean-track {
            display: grid; grid-template-columns: repeat(9, minmax(0, 1fr));
            gap: 6px; margin: 12px 0 20px;
        }
        .clean-track span {
            align-items: center; background: #fff; border: 1px solid var(--adip-border);
            border-radius: 5px; color: #605e5c; display: flex; gap: 7px;
            min-height: 38px; padding: 5px 7px;
        }
        .clean-track b {
            align-items: center; background: #f3f2f1; border-radius: 50%;
            display: inline-flex; flex: 0 0 22px; font-size: 11px;
            height: 22px; justify-content: center;
        }
        .clean-track small { font-size: 10px; line-height: 1.15; }
        .clean-track .done b { background: #e8f2fb; color: #0f6cbd; }
        .clean-track .active { background: #fff8d6; border-color: #f2c811; color: #252423; }
        .clean-track .active b { background: #f2c811; color: #252423; }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
            justify-content: flex-start; text-align: left; white-space: pre-line;
        }
        @media (max-width: 1100px) {
            .clean-track { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 600px) {
            .clean-track { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## ADIP / :green[Clean]")
    st.sidebar.caption(
        f"{st.session_state.get('uploaded_filename', 'dataset.csv')} · "
        f"{len(current):,} rows"
    )
    score = quality_metrics(current)["quality_score"]
    st.sidebar.metric("Data quality score", f"{score}")
    st.sidebar.progress(score / 100)
    st.sidebar.markdown("---")
    for index, title in enumerate(stage_titles):
        state = "✓" if done.get(index) else str(index)
        risk = stage_risks[index]
        label = f"{state}  {title}\n\nRisk: {risk}"
        if st.sidebar.button(
            label,
            key=f"cleaning_navigate_{index}",
            type="primary" if active_stage == index else "secondary",
            use_container_width=True,
        ):
            st.session_state["cleaning_stage"] = index
            st.rerun()
    st.sidebar.caption("Original file is read-only. Every applied fix is versioned.")

    stage_open_issues = (
        detect_stage_issues(current, active_stage)
        if 1 <= active_stage <= 6 else []
    )
    if active_stage == 4:
        key_col = st.session_state.get(
            "cleaning_key_duplicate_column", "(none)"
        )
        if key_col != "(none)":
            duplicate_count = int(current.duplicated(subset=[key_col]).sum())
            if duplicate_count:
                stage_open_issues.append({
                    "id": f"key-duplicates:{key_col}",
                    "action": "drop_key_duplicates",
                    "column": key_col,
                    "title": f"Repeated key values in {key_col}",
                    "count": duplicate_count,
                    "severity": "medium",
                })
    if active_stage == 6:
        for column in current.columns:
            name = str(column).casefold()
            if not any(term in name for term in ("age", "percent", "percentage")):
                continue
            values = pd.to_numeric(current[column], errors="coerce")
            impossible = values.notna() & (values < 0)
            if "percent" in name or "percentage" in name:
                impossible |= values > 100
            if impossible.any():
                upper = 100 if ("percent" in name or "percentage" in name) else None
                stage_open_issues.insert(0, {
                    "id": f"bounds:{column}",
                    "action": "replace_out_of_bounds_with_missing",
                    "column": str(column),
                    "lower": 0,
                    "upper": upper,
                    "title": f"Impossible values in {column}",
                    "count": int(impossible.sum()),
                    "severity": "high",
                })
    open_issues = [
        issue for issue in stage_open_issues
        if f"{active_stage}:{issue['id']}" not in skipped_issues
    ]

    stage_title = stage_titles[active_stage]
    title = (
        f"Stage {active_stage}: {stage_title}"
        if active_stage else "Stage 0: Snapshot and baseline"
    )
    subtitle = [
        "Preserve the original and record a measurable starting point.",
        "Mechanical fixes that never change what a value means.",
        "Make sure numbers are numbers and dates are dates.",
        "Same thing, same spelling. You confirm every merge.",
        "Remove repeated records. Key duplicates need your choice.",
        "Fill or remove gaps with a reason, and mark what was filled.",
        "Unusual does not mean wrong. Review before changing values.",
        "Prepare safe-to-train code; preprocessing is fitted on training data only.",
        "Compare the baseline and final data and download the complete package.",
    ][active_stage]
    top_left, top_right = st.columns([3, 2])
    with top_left:
        st.markdown(f"## {title}")
        st.caption(subtitle)
    with top_right:
        badges = st.columns(3)
        badges[0].metric("Risk", stage_risks[active_stage])
        issue_count = len(open_issues)
        if active_stage == 8:
            issue_count = sum(
                1
                for stage_number in range(1, 7)
                for issue_item in detect_stage_issues(current, stage_number)
                if f"{stage_number}:{issue_item['id']}" not in skipped_issues
            )
        badges[1].metric("Issues", f"{issue_count} open")
        badges[2].metric("Version", f"v{current_version['number']}")
    track = "".join(
        f'<span class="{"active" if i == active_stage else "done" if done.get(i) else ""}">'
        f"<b>{i}</b><small>{escape(stage_titles[i])}</small></span>"
        for i in range(len(stage_titles))
    )
    st.markdown(f'<div class="clean-track">{track}</div>', unsafe_allow_html=True)
    if active_stage == 4:
        st.selectbox(
            "Optional key column for key-duplicate review",
            ["(none)"] + [str(column) for column in current.columns],
            key="cleaning_key_duplicate_column",
        )

    if active_stage == 0:
        report = st.session_state["cleaning_quality_baseline"]
        st.markdown("### Stage 0 · Snapshot and baseline")
        metric_cols = st.columns(5)
        metric_cols[0].metric("Rows", f"{report['rows']:,}")
        metric_cols[1].metric("Columns", f"{report['columns']:,}")
        metric_cols[2].metric("Missing cells", f"{report['missing_cells']:,}")
        metric_cols[3].metric("Missing values", f"{report['missing_percentage']:.1f}%")
        metric_cols[4].metric("Duplicates", f"{report['duplicate_rows']:,}")
        st.caption("Version 0 is an untouched snapshot. Version 1 is the working copy.")
        st.dataframe(baseline.head(100), hide_index=True, use_container_width=True)
        if st.button("Begin Stage 1", type="primary", key="cleaning_begin_stage1"):
            st.session_state["cleaning_stage_done"][0] = True
            st.session_state["cleaning_stage"] = 1
            st.rerun()
        return

    if active_stage == 8:
        comparison = build_comparison_report(baseline, current)
        before, after = comparison["before"], comparison["after"]
        summary_cols = st.columns(5)
        summary_cols[0].metric(
            "Quality score", f"{before['quality_score']} → {after['quality_score']}"
        )
        summary_cols[1].metric(
            "Rows", f"{before['rows']:,} → {after['rows']:,}",
            delta=f"-{comparison['rows_removed']:,} removed",
        )
        summary_cols[2].metric(
            "Missingness",
            f"{before['missing_percentage']:.1f}% → {after['missing_percentage']:.1f}%",
        )
        summary_cols[3].metric(
            "Duplicates", f"{before['duplicate_rows']:,} → {after['duplicate_rows']:,}"
        )
        summary_cols[4].metric("Open issues", f"{issue_count:,}")
        lost_share = (
            comparison["rows_removed"] / before["rows"]
            if before["rows"] else 0
        )
        if lost_share > 0.2:
            st.warning(
                f"{lost_share:.1%} of the original rows were removed. "
                "Review whether the remaining sample is still representative."
            )
        side_effect_warnings = []
        for column, measures in comparison["statistics"].items():
            for measure in ("mean", "std"):
                old = measures[measure]["before"]
                new = measures[measure]["after"]
                if old not in (None, 0) and new is not None:
                    change = abs(new - old) / abs(old)
                    if change > 0.2:
                        side_effect_warnings.append(
                            f"{column}: {measure} changed by {change:.1%}."
                        )
        for column in baseline.columns:
            if column not in current.columns:
                continue
            if pd.api.types.is_numeric_dtype(current[column].dtype):
                continue
            before_count = int(baseline[column].nunique(dropna=True))
            after_count = int(current[column].nunique(dropna=True))
            if before_count > 1 and after_count <= 1:
                side_effect_warnings.append(
                    f"{column}: category count collapsed from {before_count} "
                    f"to {after_count}."
                )
        target_column = st.session_state.get("cleaning_target_column")
        if target_column and target_column in baseline.columns and target_column in current.columns:
            before_mix = baseline[target_column].value_counts(
                normalize=True, dropna=True
            )
            after_mix = current[target_column].value_counts(
                normalize=True, dropna=True
            )
            for label in before_mix.index.union(after_mix.index):
                old_share = float(before_mix.get(label, 0))
                new_share = float(after_mix.get(label, 0))
                if abs(new_share - old_share) > 0.1:
                    side_effect_warnings.append(
                        f"Target class {label!r} changed from "
                        f"{old_share:.1%} to {new_share:.1%}."
                    )
        common_numeric = [
            column for column in baseline.columns
            if column in current.columns
            and pd.to_numeric(baseline[column], errors="coerce").notna().sum() >= 2
            and pd.to_numeric(current[column], errors="coerce").notna().sum() >= 2
        ]
        if len(common_numeric) > 1:
            before_corr = pd.DataFrame({
                column: pd.to_numeric(baseline[column], errors="coerce")
                for column in common_numeric
            }).corr()
            after_corr = pd.DataFrame({
                column: pd.to_numeric(current[column], errors="coerce")
                for column in common_numeric
            }).corr()
            for left_index, left in enumerate(common_numeric):
                for right in common_numeric[left_index + 1:]:
                    old_corr = before_corr.loc[left, right]
                    new_corr = after_corr.loc[left, right]
                    if pd.notna(old_corr) and pd.notna(new_corr) and abs(
                        new_corr - old_corr
                    ) > 0.3:
                        side_effect_warnings.append(
                            f"Correlation between {left} and {right} changed "
                            f"from {old_corr:.2f} to {new_corr:.2f}."
                        )
        if side_effect_warnings:
            st.warning(
                "Possible cleaning side effects:\n\n- "
                + "\n- ".join(side_effect_warnings)
            )
        st.subheader("Before and after")
        st.dataframe(pd.DataFrame([
            {"Measure": "Rows", "Before": before["rows"], "After": after["rows"]},
            {"Measure": "Columns", "Before": before["columns"], "After": after["columns"]},
            {"Measure": "Missing cells", "Before": before["missing_cells"], "After": after["missing_cells"]},
            {"Measure": "Missingness (%)", "Before": before["missing_percentage"], "After": after["missing_percentage"]},
            {"Measure": "Exact duplicates", "Before": before["duplicate_rows"], "After": after["duplicate_rows"]},
        ]), hide_index=True, use_container_width=True)
        statistic_rows = []
        for column, measures in comparison["statistics"].items():
            for measure, values in measures.items():
                statistic_rows.append({
                    "Column": column,
                    "Measure": "Median" if measure == "50%" else measure.title(),
                    "Before": values["before"],
                    "After": values["after"],
                })
        if statistic_rows:
            with st.expander("Numeric summary statistics", expanded=False):
                st.dataframe(
                    pd.DataFrame(statistic_rows),
                    hide_index=True,
                    use_container_width=True,
                )
        st.subheader("Final quality gate")
        missing_ack = st.checkbox(
            "I reviewed missing values that remain",
            key="cleaning_missing_ack",
        )
        target = st.session_state.get("cleaning_target_column")
        pending_type_issues = detect_stage_issues(current, 2)
        pending_category_issues = detect_stage_issues(current, 3)
        pending_impossible = False
        for column in current.columns:
            column_name = str(column).casefold()
            if not any(term in column_name for term in ("age", "percent", "percentage")):
                continue
            numeric_values = pd.to_numeric(current[column], errors="coerce")
            invalid = numeric_values < 0
            if "percent" in column_name or "percentage" in column_name:
                invalid |= numeric_values > 100
            pending_impossible |= bool(invalid.any())
        quality_checks = [
            ("No fully empty rows", not bool(current.isna().all(axis=1).any())),
            ("No fully empty columns", not bool(current.isna().all(axis=0).any())),
            ("No exact duplicate rows", not bool(current.duplicated().any())),
            (
                "Missing values acknowledged",
                not bool(current.isna().any().any()) or missing_ack,
            ),
            ("Data types reviewed", not pending_type_issues),
            ("Category labels reviewed", not pending_category_issues),
            ("No obvious impossible bounds", not pending_impossible),
            (
                "Target selected for supervised modeling",
                st.session_state.get("cleaning_model_task") == "Unsupervised"
                or bool(target),
            ),
            ("At least one row remains", len(current) > 0),
        ]
        st.dataframe(pd.DataFrame([
            {"Check": name, "Result": "PASS" if passed else "REVIEW"}
            for name, passed in quality_checks
        ]), hide_index=True, use_container_width=True)
        if any(not passed for _, passed in quality_checks):
            st.warning("Review the failed quality-gate items before calling this modeling-ready.")
        numeric_columns = [
            column for column in current.columns
            if pd.api.types.is_numeric_dtype(current[column].dtype)
        ]
        if numeric_columns:
            chart_column = st.selectbox(
                "Overlay a numeric distribution",
                numeric_columns,
                key="cleaning_comparison_column",
            )
            chart_left, chart_right = st.columns(2)
            chart_left.caption("Baseline")
            chart_left.plotly_chart(
                px.histogram(baseline, x=chart_column, nbins=30),
                use_container_width=True,
                key="cleaning_comparison_baseline_histogram",
            )
            chart_right.caption("Final")
            chart_right.plotly_chart(
                px.histogram(current, x=chart_column, nbins=30),
                use_container_width=True,
                key="cleaning_comparison_final_histogram",
            )
        st.subheader("Cleaning log")
        st.dataframe(pd.DataFrame(st.session_state["cleaning_log"]),
                     hide_index=True, use_container_width=True)
        actions = st.session_state.get("cleaning_approved_actions", [])
        model_code = st.session_state.get("cleaning_modeling_script", "")
        package = BytesIO()
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "source_data.csv",
                baseline.to_csv(index=False).encode("utf-8-sig"),
            )
            archive.writestr(
                "cleaned_data.csv",
                current.to_csv(index=False).encode("utf-8-sig"),
            )
            archive.writestr(
                "cleaning_log.json",
                json.dumps(st.session_state["cleaning_log"], indent=2, default=str),
            )
            archive.writestr(
                "quality_comparison.json",
                json.dumps(comparison, indent=2, default=str),
            )
            archive.writestr(
                "data_dictionary.csv",
                build_data_dictionary(current).to_csv(index=False),
            )
            archive.writestr("modeling_preparation.py", model_code)
            archive.writestr(
                "reproduce_cleaning.py",
                _cleaning_reproducible_script(actions),
            )
            with open(
                os.path.join(os.path.dirname(__file__), "cleaning.py"),
                encoding="utf-8",
            ) as cleaning_module:
                archive.writestr("cleaning.py", cleaning_module.read())
        st.download_button(
            "Download modeling-ready package (.zip)",
            data=package.getvalue(),
            file_name="adip_modeling_ready_package.zip",
            mime="application/zip",
            type="primary",
            key="download_cleaning_package",
        )
        st.download_button(
            "Download cleaned CSV",
            current.to_csv(index=False).encode("utf-8-sig"),
            file_name="cleaned_data.csv",
            mime="text/csv",
            key="download_staged_cleaned_csv",
        )
        return

    if active_stage == 7:
        st.subheader("Modeling preparation")
        st.info(
            "This stage generates code only. Imputers, encoders, and scalers are "
            "fitted after the train/test split to avoid leakage."
        )
        columns = [str(column) for column in current.columns]
        task = st.radio(
            "Task type",
            ["Classification", "Regression", "Unsupervised"],
            horizontal=True,
            key="cleaning_model_task",
        )
        target = st.selectbox(
            "Target column",
            [""] + columns,
            key="cleaning_target_column",
            disabled=task == "Unsupervised",
        )
        scale = st.selectbox(
            "Numeric feature scaling",
            ["Do not scale", "Standardize numeric features", "Scale numeric features to 0–1"],
            key="cleaning_scaling",
        )
        test_share = st.slider(
            "Test-set share",
            min_value=0.1,
            max_value=0.4,
            value=0.2,
            step=0.05,
            key="cleaning_test_share",
        )
        if target and task != "Unsupervised":
            st.session_state["cleaning_target_column"] = target
            if task == "Classification":
                counts = current[target].value_counts(normalize=True, dropna=True)
                if len(counts) > 1 and counts.min() < 0.1:
                    st.warning(
                        "The target classes are imbalanced; the generated code "
                        "uses stratified splitting and class weights."
                    )
        if st.button(
            "Generate modeling preparation code",
            type="primary",
            disabled=task != "Unsupervised" and not target,
            key="generate_modeling_preparation",
        ):
            code = _modeling_preparation_code(target, task, scale, test_share)
            st.session_state["cleaning_modeling_script"] = code
            st.session_state["cleaning_stage_done"][7] = True
        code = st.session_state.get("cleaning_modeling_script")
        if code:
            st.code(code, language="python")
            st.download_button(
                "Download modeling preparation script",
                code,
                file_name="modeling_preparation.py",
                mime="text/x-python",
                key="download_modeling_preparation",
            )
        if st.button(
            "Next stage: Compare",
            type="primary",
            key="cleaning_next_compare",
        ):
            st.session_state["cleaning_stage_done"][7] = bool(code)
            st.session_state["cleaning_stage"] = 8
            st.rerun()
        return

    st.subheader("Dataset preview")
    st.dataframe(current.head(9), hide_index=True, use_container_width=True)
    if active_stage == 1:
        st.caption(
            "Encoding problems are not inferred from parsed values. If characters "
            "look corrupted, reload the source using the correct encoding."
        )
    elif active_stage == 2:
        st.caption(
            "Identifier-like columns are excluded from numeric conversion so "
            "leading-zero identifiers are not treated as measurements."
        )
    elif active_stage == 5:
        st.markdown("**Missingness diagnosis**")
        missing_summary = pd.DataFrame([
            {
                "Column": str(column),
                "Missing": int(current[column].isna().sum()),
                "Missing (%)": (
                    float(current[column].isna().mean() * 100)
                    if len(current) else 0.0
                ),
            }
            for column in current.columns
        ])
        st.dataframe(
            missing_summary.sort_values("Missing (%)", ascending=False),
            hide_index=True,
            use_container_width=True,
        )
    if active_stage == 4:
        st.caption(
            "Key duplicates are reviewed separately; removing repeated keys keeps "
            "the first or last row only, based on your choice."
        )

    issue_col, action_col = st.columns([1.05, 0.95], gap="medium")
    selected_id = st.session_state.get("cleaning_selected_issue")
    if selected_id not in {issue["id"] for issue in open_issues}:
        selected_id = open_issues[0]["id"] if open_issues else None
        st.session_state["cleaning_selected_issue"] = selected_id
    with issue_col:
        st.markdown("### Issues in this stage")
        if not open_issues:
            st.success("No open issues were detected in this stage.")
        for issue in stage_open_issues:
            skipped = f"{active_stage}:{issue['id']}" in skipped_issues
            with st.container():
                severity_label = (
                    "safe" if issue["severity"] == "low"
                    else "decide" if issue["severity"] in {"medium", "review"}
                    else "high"
                )
                st.markdown(
                    f'<div class="clean-card"><b>{issue["title"]}</b>'
                    f'<br><span class="clean-muted">{issue["count"]:,} affected · '
                    f'{severity_label}{" · skipped" if skipped else ""}</span></div>',
                    unsafe_allow_html=True,
                )
                if not skipped and st.button(
                    "Review",
                    key=f"cleaning_select_{active_stage}_{issue['id']}",
                    use_container_width=True,
                ):
                    st.session_state["cleaning_selected_issue"] = issue["id"]
                    st.session_state.pop("cleaning_pending_preview", None)
                    st.rerun()
    issue = next(
        (candidate for candidate in open_issues if candidate["id"] == selected_id),
        None,
    )
    with action_col:
        if issue is None:
            st.markdown("### Suggested next step")
            st.write(
                "There are no unresolved findings in this stage. Continue when "
                "you are ready, or inspect a skipped issue in the log."
            )
        else:
            st.markdown(f"### {issue['title']}")
            st.markdown(
                f'<div class="clean-card"><b>Suggested fix:</b> Review the '
                f'evidence, preview the effect, then apply or skip it.</div>',
                unsafe_allow_html=True,
            )
            action, parameters = _cleaning_action_parameters(active_stage, issue)
            if action == "treat_missing":
                strategy = parameters.pop("strategy")
                action = {
                    "Median": "fill_median",
                    "Mean": "fill_mean",
                    "Most frequent": "fill_mode",
                    "Use Unknown": "fill_unknown",
                    "Forward fill": "forward_fill",
                    "Interpolate": "interpolate",
                    "Drop rows": "drop_missing_rows",
                    "Drop column": "drop_missing_column",
                    "Use a value I enter": "fill_constant",
                }.get(strategy)
                if action == "fill_constant":
                    parameters["value"] = parameters.get("value", "")
            elif action == "review_outliers":
                strategy = parameters.pop("strategy")
                action = {
                    "Flag only": "flag_outliers",
                    "Cap to IQR limits": "cap_outliers",
                    "Remove rows": "drop_outliers",
                }[strategy]

            preview_signature = json.dumps(
                {
                    "version": current_version["number"],
                    "stage": active_stage,
                    "issue": issue["id"],
                    "action": action,
                    "parameters": parameters,
                },
                sort_keys=True,
                default=str,
            )
            if st.button(
                "Preview fix",
                type="primary",
                key=f"preview_cleaning_{active_stage}_{issue['id']}",
                disabled=action is None,
            ):
                try:
                    preview, impact = apply_reviewed_action(
                        current, action, parameters
                    )
                    st.session_state["cleaning_pending_preview"] = {
                        "signature": preview_signature,
                        "data": preview,
                        "impact": impact,
                        "action": action,
                        "parameters": parameters,
                        "issue": issue,
                        "stage": active_stage,
                    }
                except (TypeError, ValueError, OverflowError) as error:
                    st.error(f"Could not preview this fix: {error}")
            pending = st.session_state.get("cleaning_pending_preview")
            if pending and pending.get("signature") == preview_signature:
                impact = pending["impact"]
                if impact["failed_values"]:
                    st.warning(
                        "Values that could not be converted: "
                        + ", ".join(map(str, impact["failed_values"][:20]))
                    )
                st.caption(
                    f"Preview impact: {impact['rows_affected']:,} row(s) and "
                    f"{impact['cells_affected']:,} cell(s)."
                )
                if issue["action"] == "treat_missing":
                    column = issue["column"]
                    before_values = pd.to_numeric(current[column], errors="coerce")
                    after_values = pd.to_numeric(
                        pending["data"][column], errors="coerce"
                    )
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Measure": "Mean",
                                "Before": before_values.mean(),
                                "After": after_values.mean(),
                            },
                            {
                                "Measure": "Median",
                                "Before": before_values.median(),
                                "After": after_values.median(),
                            },
                            {
                                "Measure": "Standard deviation",
                                "Before": before_values.std(),
                                "After": after_values.std(),
                            },
                        ]),
                        hide_index=True,
                        use_container_width=True,
                    )
                before_col, after_col = st.columns(2)
                with before_col:
                    st.caption("Before")
                    if issue["action"] == "drop_key_duplicates":
                        before_sample = current.loc[
                            current.duplicated(
                                subset=[issue["column"]], keep=False
                            )
                        ].head(8)
                    elif issue["action"] == "drop_exact_duplicates":
                        before_sample = current.loc[
                            current.duplicated(keep=False)
                        ].head(8)
                    else:
                        before_sample = current.head(8)
                    st.dataframe(before_sample, hide_index=True)
                with after_col:
                    st.caption("After")
                    if issue["action"] == "drop_key_duplicates":
                        after_sample = pending["data"].loc[
                            pending["data"].duplicated(
                                subset=[issue["column"]], keep=False
                            )
                        ].head(8)
                    elif issue["action"] == "drop_exact_duplicates":
                        after_sample = pending["data"].loc[
                            pending["data"].duplicated(keep=False)
                        ].head(8)
                    else:
                        after_sample = pending["data"].head(8)
                    st.dataframe(after_sample, hide_index=True)
                if st.button(
                    "Apply fix",
                    type="primary",
                    key=f"apply_cleaning_{active_stage}_{issue['id']}",
                ):
                    if not impact["rows_affected"] and not impact["cells_affected"]:
                        st.info("This fix would not change the dataset.")
                    else:
                        new_number = current_version["number"] + 1
                        versions.append({
                            "number": new_number,
                            "stage": stage_title,
                            "data": pending["data"],
                        })
                        entry = {
                            "Version": new_number,
                            "Stage": stage_title,
                            "Issue": issue["title"],
                            "Action": pending["action"],
                            "Parameters": pending["parameters"],
                            "Decision": "Applied",
                            "Rows affected": impact["rows_affected"],
                            "Cells affected": impact["cells_affected"],
                        }
                        st.session_state["cleaning_versions"] = versions
                        st.session_state["cleaning_log"].append(entry)
                        st.session_state.setdefault(
                            "cleaning_approved_actions", []
                        ).append({
                            "stage": stage_title,
                            "title": issue["title"],
                            "action": pending["action"],
                            "parameters": pending["parameters"],
                        })
                        st.session_state.pop("cleaning_pending_preview", None)
                        try:
                            st.session_state["cleaning_current_profile"] = (
                                profile_cleaning_dataset(pending["data"])
                            )
                            st.session_state.pop("cleaning_profile_error", None)
                        except requests.RequestException as error:
                            st.session_state["cleaning_profile_error"] = (
                                f"The change was saved as Version {new_number}, but "
                                f"the profile could not be refreshed: {error}"
                            )
                        except (KeyError, TypeError, ValueError) as error:
                            st.session_state["cleaning_profile_error"] = (
                                f"The change was saved as Version {new_number}, but "
                                f"the refreshed profile was invalid: {error}"
                            )
                        st.rerun()
            if st.button(
                "Skip issue",
                key=f"skip_cleaning_{active_stage}_{issue['id']}",
            ):
                skipped_issues.add(f"{active_stage}:{issue['id']}")
                st.session_state["cleaning_stage_skipped_issues"] = list(
                    skipped_issues
                )
                st.session_state["cleaning_log"].append({
                    "Version": current_version["number"],
                    "Stage": stage_title,
                    "Issue": issue["title"],
                    "Action": "Skip",
                    "Parameters": {},
                    "Decision": "Skipped by user",
                    "Rows affected": 0,
                    "Cells affected": 0,
                })
                st.session_state.pop("cleaning_pending_preview", None)
                st.rerun()
        if st.button(
            "Undo last change",
            key=f"undo_cleaning_{active_stage}",
            disabled=len(versions) <= 2,
        ):
            prior = versions[-2]["data"].copy(deep=True)
            new_number = current_version["number"] + 1
            versions.append({
                "number": new_number,
                "stage": f"Undo Version {current_version['number']}",
                "data": prior,
            })
            st.session_state["cleaning_versions"] = versions
            st.session_state["cleaning_log"].append({
                "Version": new_number,
                "Stage": stage_title,
                "Issue": "Restore previous version",
                "Action": "Undo",
                "Parameters": {},
                "Decision": "Restored prior version",
                "Rows affected": 0,
                "Cells affected": 0,
            })
            st.session_state.pop("cleaning_pending_preview", None)
            st.rerun()

    if active_stage == 7:
        return
    st.markdown("---")
    previous_col, spacer, next_col = st.columns([1, 3, 1])
    with previous_col:
        if st.button(
            "Previous stage",
            disabled=active_stage == 0,
            key=f"cleaning_previous_{active_stage}",
        ):
            st.session_state["cleaning_stage"] = active_stage - 1
            st.rerun()
    with next_col:
        if st.button(
            "Next stage",
            type="primary",
            key=f"cleaning_next_{active_stage}",
        ):
            for issue in open_issues:
                skipped_issues.add(f"{active_stage}:{issue['id']}")
                st.session_state["cleaning_log"].append({
                    "Version": current_version["number"],
                    "Stage": stage_title,
                    "Issue": issue["title"],
                    "Action": "Skip stage",
                    "Parameters": {},
                    "Decision": "Skipped by user",
                    "Rows affected": 0,
                    "Cells affected": 0,
                })
            st.session_state["cleaning_stage_skipped_issues"] = list(skipped_issues)
            st.session_state["cleaning_stage_done"][active_stage] = True
            st.session_state["cleaning_stage"] = min(active_stage + 1, 8)
            st.session_state.pop("cleaning_pending_preview", None)
            st.rerun()


def render_reasoning_modeling() -> None:
    st.header("Modeling and Reasoning")
    st.caption(
        "A student-led workflow: code checks the data, you approve every decision, "
        "and training runs in your own environment."
    )
    st.progress(1 / 12, text="Step 1 of 12 · Frame the problem")

    uploaded_dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(uploaded_dataset, pd.DataFrame) or uploaded_dataset.empty:
        st.info("Upload a non-empty dataset on the Analysis page to start.")
        return

    dataset = uploaded_dataset
    dataset_source = "Uploaded dataset"
    signature = st.session_state.get("dataset_signature", "current-dataset")
    modeling_signature = str(signature)
    versions = st.session_state.get("cleaning_versions")
    if (
        st.session_state.get("cleaning_workflow_signature") == signature
        and isinstance(versions, list)
        and versions
        and isinstance(versions[-1].get("data"), pd.DataFrame)
    ):
        dataset = versions[-1]["data"]
        dataset_source = f"Cleaning working copy · Version {versions[-1]['number']}"
        modeling_signature = f"{signature}:cleaning-v{versions[-1]['number']}"

    if st.session_state.get("modeling_workflow_signature") != modeling_signature:
        st.session_state["modeling_workflow_signature"] = modeling_signature
        st.session_state.pop("modeling_problem_card", None)
        st.session_state.pop("modeling_problem_error", None)

    summary = st.columns(4)
    summary[0].metric("Rows", f"{len(dataset):,}")
    summary[1].metric("Columns", f"{len(dataset.columns):,}")
    summary[2].metric("Missing cells", f"{int(dataset.isna().to_numpy().sum()):,}")
    summary[3].metric("Exact duplicate rows", f"{int(dataset.duplicated().sum()):,}")
    st.caption(f"Problem framing uses: {dataset_source}")
    if dataset.duplicated().any():
        st.warning(
            "Exact duplicate rows remain. Step 2 will require them to be resolved "
            "before the data can be split."
        )

    st.subheader("Step 1 · Frame the problem")
    st.write(
        "Confirm the outcome and how success will be measured before any model is trained."
    )
    target_options = [""] + [str(column) for column in dataset.columns]
    target_column = st.selectbox(
        "What are you predicting?",
        target_options,
        format_func=lambda value: value or "Select a target column",
        key="modeling_problem_target",
    )
    if not target_column:
        st.info("Choose the outcome column to see task and metric suggestions.")
        return

    suggested_task = suggest_task_type(dataset[target_column])
    task_options = ["Classification", "Regression"]
    task_type = st.selectbox(
        "Task type",
        task_options,
        index=task_options.index(suggested_task),
        key="modeling_problem_task",
        help="The data suggests a task; you make and confirm the final choice.",
    )
    st.caption(f"Code suggestion from target values: {suggested_task}.")

    metric_options = list(MODEL_METRICS[task_type])
    metric = st.selectbox(
        "Main metric",
        metric_options,
        key=f"modeling_problem_metric_{task_type.casefold()}",
    )
    st.caption(MODEL_METRICS[task_type][metric])

    validation_strategy = st.selectbox(
        "Validation strategy",
        VALIDATION_STRATEGIES,
        key="modeling_problem_validation_strategy",
        help=(
            "Use time-based validation for future prediction and group-based "
            "validation when records from one entity must stay together."
        ),
    )
    validation_column = None
    if validation_strategy == "Time-based":
        date_options = [
            column
            for column in date_column_candidates(dataset)
            if column != target_column
        ]
        if date_options:
            validation_column = st.selectbox(
                "Date / time column",
                date_options,
                key="modeling_problem_time_column",
            )
        else:
            st.warning(
                "No date-like field was detected. Review the date column during "
                "cleaning before choosing time-based validation."
            )
    elif validation_strategy == "Group-based":
        group_options = [
            str(column)
            for column in dataset.columns
            if str(column) != target_column
        ]
        if group_options:
            validation_column = st.selectbox(
                "Entity / group column",
                group_options,
                key="modeling_problem_group_column",
            )
        else:
            st.warning("Group-based validation needs a non-target group column.")

    wrong_prediction_cost = st.text_area(
        "What is the cost of a wrong prediction?",
        placeholder="For example: a false negative delays support for a customer at risk.",
        max_chars=1000,
        key="modeling_problem_error_cost",
    )
    draft = {
        "target": target_column,
        "task": task_type,
        "metric": metric,
        "validation": validation_strategy,
        "validation_column": validation_column,
        "wrong_prediction_cost": wrong_prediction_cost.strip(),
        "dataset_signature": modeling_signature,
    }
    fingerprint = hashlib.sha256(
        json.dumps(draft, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    confirmation_prefix = "modeling_problem_confirmation_"
    confirmation_key = f"{confirmation_prefix}{fingerprint}"
    for existing_key in list(st.session_state):
        if existing_key.startswith(confirmation_prefix) and existing_key != confirmation_key:
            st.session_state.pop(existing_key, None)
    confirmed = st.checkbox(
        "I confirm the target, task, metric, validation strategy, and stated cost.",
        key=confirmation_key,
    )

    valid_validation_choice = (
        validation_strategy in {"Random", "Stratified"}
        or validation_column is not None
    )
    if st.button(
        "Confirm problem and create card",
        type="primary",
        key="confirm_modeling_problem",
        disabled=not confirmed or not wrong_prediction_cost.strip() or not valid_validation_choice,
    ):
        try:
            card = build_problem_card(
                dataset,
                target_column=target_column,
                task_type=task_type,
                metric=metric,
                validation_strategy=validation_strategy,
                validation_column=validation_column,
                wrong_prediction_cost=wrong_prediction_cost,
                dataset_signature=modeling_signature,
            )
            st.session_state["modeling_problem_card"] = card
            st.session_state.pop("modeling_problem_error", None)
        except ValueError as error:
            st.session_state["modeling_problem_error"] = {
                "fingerprint": fingerprint,
                "message": str(error),
            }

    problem_error = st.session_state.get("modeling_problem_error")
    if (
        isinstance(problem_error, dict)
        and problem_error.get("fingerprint") == fingerprint
    ):
        st.error(problem_error["message"])

    card = st.session_state.get("modeling_problem_card")
    card_matches_draft = (
        isinstance(card, dict)
        and card.get("dataset_signature") == modeling_signature
        and card.get("problem")
        == {
            "target": target_column,
            "task_type": task_type,
            "metric": metric,
            "validation_strategy": validation_strategy,
            "validation_column": validation_column,
            "wrong_prediction_cost": wrong_prediction_cost.strip(),
        }
    )
    if card_matches_draft:
        st.success("Problem card confirmed. Step 1 gate passed.")
        problem = card["problem"]
        problem_columns = st.columns(4)
        problem_columns[0].metric("Target", problem["target"])
        problem_columns[1].metric("Task", problem["task_type"])
        problem_columns[2].metric("Main metric", problem["metric"])
        problem_columns[3].metric(
            "Validation",
            problem["validation_strategy"],
        )
        if card["target_summary"]["class_balance"]:
            st.caption("Target class balance")
            st.dataframe(
                pd.DataFrame(card["target_summary"]["class_balance"]),
                hide_index=True,
                use_container_width=True,
            )
        st.download_button(
            "Download problem card (.json)",
            data=json.dumps(card, indent=2).encode("utf-8"),
            file_name="problem_card.json",
            mime="application/json",
            key="download_modeling_problem_card",
        )
    elif isinstance(card, dict):
        st.info("The current selections differ from the saved card. Confirm them again.")

    st.subheader("Reasoning phase · gated")
    st.info(
        "The coach will explain results only after Step 6 validates a results file. "
        "Diagnostics in Step 8 are computed by code first; every later claim must "
        "point to an evidence ID. No model is trained and no AI diagnosis is made here."
    )
    with st.expander("12-step workflow roadmap", expanded=False):
        roadmap = [
            ("1", "Frame the problem", "Passed" if card_matches_draft else "Current"),
            ("2", "Split the data", "Next · not built" if card_matches_draft else "Locked"),
            ("3", "Set baselines", "Locked"),
            ("4", "Build preprocessing pipeline", "Locked"),
            ("5", "Choose candidate models", "Locked"),
            ("6", "Train and validate in Colab", "Locked"),
            ("7", "Compare and select", "Locked"),
            ("8", "Diagnose with code", "Locked"),
            ("9", "Explain with evidence", "Locked"),
            ("10", "Choose one experiment", "Locked"),
            ("11", "Run, log, and compare", "Locked"),
            ("12", "Finalize and evaluate once", "Locked"),
        ]
        st.dataframe(
            pd.DataFrame(roadmap, columns=["Step", "Playbook stage", "Status"]),
            hide_index=True,
            use_container_width=True,
        )


st.set_page_config(
    page_title="ADIP Analysis Workbench",
    page_icon="✣",
    layout="wide",
)

page = st.session_state.get("active_workflow", "Analysis")
if page not in PAGES:
    page = "Analysis"
    st.session_state["active_workflow"] = page
if st.session_state.get("workspace_navigation") not in PAGES:
    st.session_state["workspace_navigation"] = page

if page == "Analysis":
    from analysis_workbench import render

    render(render_analysis_chat, render_analysis_upload, render_profile)
elif page == "Research and Data Collection":
    render_data_preparation()
elif page == "Post-Analysis Diagnostics":
    render_post_analysis()
elif page == "Descriptive Analysis":
    render_descriptive()
elif page == "Cleaning":
    render_cleaning()
else:
    render_reasoning_modeling()

with st.sidebar.expander("Other workspaces", expanded=False):
    selected_page = st.radio(
        "Workflow",
        PAGES,
        index=PAGES.index(page),
        label_visibility="collapsed",
        key="workspace_navigation",
    )
if selected_page != page:
    st.session_state["active_workflow"] = selected_page
    st.rerun()
