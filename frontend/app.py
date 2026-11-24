from io import BytesIO
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from analysis_advanced import (
    cohort_comparison,
    model_readiness,
    multivariate_anomaly_screen,
)
from causal_analysis import map_conditional_target_relationships
from analysis_statistics import screen_target_associations
from analysis_time_series import analyze_time_series
from analysis_recommendations import build_analysis_recommendations
from cleaning import apply_cleaning_actions
from data_preparation import render_data_preparation
from descriptive_analysis import (
    render_descriptive_analysis as render_descriptive_analytics,
)
from post_analysis_diagnostics import (
    render_supporting_profile_signals,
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


def render_analysis_theme() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1680px;
            padding-top: 1.25rem;
        }
        [data-testid="stMetric"] {
            background: #f7f9fc;
            border: 1px solid #dfe5ec;
            border-radius: 6px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * {
            color: #344054 !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            color: #101828 !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #dfe5ec;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #dfe5ec;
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


def parse_datetime_sample(series: pd.Series) -> bool:
    sample = series.dropna()
    if sample.empty:
        return False
    if len(sample) > 100:
        positions = np.linspace(0, len(sample) - 1, num=100, dtype=int)
        sample = sample.iloc[positions]
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        return False
    return len(parsed) > 0 and parsed.notna().mean() >= 0.8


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
    severity_columns = st.columns(4)
    for column, severity in zip(
        severity_columns,
        ("critical", "high", "medium", "low"),
    ):
        column.metric(severity.title(), int(finding_counts.get(severity, 0)))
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
        st.dataframe(display_findings, hide_index=True, use_container_width=True)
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
        if pd.api.types.is_datetime64_any_dtype(dataset.iloc[:, position].dtype)
        or (
            is_categorical_dtype(dataset.iloc[:, position].dtype)
            and parse_datetime_sample(dataset.iloc[:, position])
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


def render_profile(profile: dict, dataset: pd.DataFrame) -> None:
    metadata = profile.get("metadata", {})
    quality = profile.get("data_quality", {})
    column_names = metadata.get("column_names", [str(name) for name in dataset.columns])
    dataset = dataset.copy()
    dataset.columns = column_names
    numeric_count = sum(
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
        and not pd.api.types.is_complex_dtype(dtype)
        for dtype in dataset.dtypes
    )
    categorical_count = sum(
        is_categorical_dtype(dtype) for dtype in dataset.dtypes
    )
    missing_share = (
        float(dataset.isna().mean().mean() * 100)
        if dataset.shape[0] and dataset.shape[1]
        else 0.0
    )
    st.subheader("Dataset overview")
    overview = st.columns(5)
    overview[0].metric("Records", f"{len(dataset):,}")
    overview[1].metric("Fields", f"{len(column_names):,}")
    overview[2].metric("Numeric fields", f"{numeric_count:,}")
    overview[3].metric("Categorical fields", f"{categorical_count:,}")
    overview[4].metric("Missing cells", f"{missing_share:.1f}%")
    analysis_sections = [
        ("dataset_specific_tab", "Dataset-Specific Analysis", "analysis-specific"),
        ("quality_tab", "Data Quality & Validation", "analysis-quality"),
        ("statistical_tab", "Statistical Screening", "analysis-statistics"),
        ("readiness_tab", "Model Readiness", "analysis-readiness"),
        ("anomaly_tab", "Multivariate Anomalies", "analysis-anomalies"),
        ("cohort_tab", "Representativeness", "analysis-cohorts"),
        ("tab1", "Data Preview & Schema", "analysis-preview"),
        ("tab2", "Numeric Diagnostics", "analysis-numeric"),
        ("tab3", "Categorical Features", "analysis-categorical"),
        ("tab4", "Missingness & Dynamics", "analysis-missingness"),
        ("tab5", "Bivariate & Relationship Explorer", "analysis-relationships"),
        ("tab6", "Time & Target Analysis", "analysis-time-target"),
        ("tab7", "Context & Privacy", "analysis-privacy"),
    ]
    (
        dataset_specific_tab,
        quality_tab,
        statistical_tab,
        readiness_tab,
        anomaly_tab,
        cohort_tab,
        tab1,
        tab2,
        tab3,
        tab4,
        tab5,
        tab6,
        tab7,
    ) = [st.container() for _ in analysis_sections]
    st.sidebar.markdown("#### Analysis sections")
    st.sidebar.markdown(
        "\n".join(
            f"- [{label}](#{anchor})"
            for _, label, anchor in analysis_sections
        )
    )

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
                with st.expander(
                    f"{recommendation['priority']} · {recommendation['title']}",
                    expanded=index <= 2,
                ):
                    st.markdown(f"**Dataset signal:** {recommendation['evidence']}")
                    st.markdown(f"**Why this may help:** {recommendation['why']}")
                    st.markdown(
                        f"[Open the relevant analysis section](#{recommendation['section']})"
                    )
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

        st.subheader("Conditional target DAG hypotheses")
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
                if abs(skewness) > 2:
                    diagnostics.append("highly skewed")
                elif abs(skewness) > 1:
                    diagnostics.append("moderately skewed")
                if zero_percentage >= 50:
                    diagnostics.append("zero-inflated")
                if finite_values.nunique() <= 1:
                    diagnostics.append("near-constant")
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
                    "Diagnostic": ", ".join(diagnostics) if diagnostics else "—",
                })

            if numeric_rows:
                st.dataframe(
                    pd.DataFrame(numeric_rows),
                    hide_index=True,
                    use_container_width=True,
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
        date_candidates = []
        parsed_date_columns = {}
        for position, column_name in enumerate(column_names):
            series = dataset.iloc[:, position]
            if pd.api.types.is_datetime64_any_dtype(series.dtype):
                parsed_dates = pd.to_datetime(series, errors="coerce", utc=True)
                date_candidates.append((column_name, position))
                parsed_date_columns[column_name] = parsed_dates
            elif is_categorical_dtype(series.dtype) and parse_datetime_sample(series):
                try:
                    parsed_dates = pd.to_datetime(
                        series, errors="coerce", format="mixed", utc=True
                    )
                except (TypeError, ValueError, OverflowError):
                    continue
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


def render_analysis() -> None:
    render_analysis_theme()
    st.header("1. Analysis")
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
        if st.session_state.get("dataset_signature") != signature:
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
            ):
                st.session_state.pop(key, None)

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
        st.session_state["uploaded_dataset"] = dataset
        st.session_state["dataset_encoding"] = detected_encoding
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


def render_cleaning() -> None:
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


def render_reasoning_modeling() -> None:
    st.header("4. Reason & Modeling")
    st.write(
        "Ask the model to interpret the profile for a specific goal and suggest an "
        "appropriate modeling approach. This produces guidance only; it does not train a model."
    )
    profile = st.session_state.get("profile")
    if not profile:
        st.info("Generate a data profile on the Analysis page before continuing.")
        return
    sensitive_columns = selected_sensitive_columns()
    if sensitive_columns:
        st.info(
            f"{len(sensitive_columns)} sensitive column(s) are excluded from the "
            "profile sent for reasoning."
        )

    objective = st.text_area(
        "What are you trying to understand or predict?",
        placeholder="For example: predict customer churn and identify the factors associated with it.",
        max_chars=2000,
    )
    if st.button("Create reasoning and modeling plan", type="primary", disabled=not objective.strip()):
        try:
            with st.spinner("Building a profile-informed plan..."):
                result = post_json(
                    "/reason",
                    {
                        "profile": profile_for_model(
                            profile,
                            sensitive_columns,
                        ),
                        "objective": objective.strip(),
                    },
                )
            st.session_state["reasoning_result"] = result
        except requests.RequestException as error:
            st.error(f"Could not get modeling guidance: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not read modeling guidance: {error}")

    result = st.session_state.get("reasoning_result")
    if result:
        st.markdown(result.get("reasoning", "The model did not return a plan."))
        st.caption("No model has been trained and no predictions have been generated.")


st.set_page_config(page_title="Autonomous Data Agent", layout="wide")
st.title("Autonomous Data Agent")
st.caption(f"Backend API: {API_BASE_URL}")

page = st.sidebar.selectbox("Workflow", PAGES)

if page == "Analysis":
    render_analysis()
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
