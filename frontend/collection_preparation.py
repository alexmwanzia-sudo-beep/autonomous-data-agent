from io import BytesIO
import json
import re
import zipfile

import pandas as pd
import streamlit as st


FIELD_COLUMNS = [
    "Field name",
    "What this field means",
    "Data type",
    "Required?",
    "Unit",
    "Example or allowed values",
    "Source / collection method (draft)",
]
DATA_TYPES = ["Text", "Number", "Date / time", "Category", "Yes / no"]


def _validate_field_names(names: list[str]) -> str | None:
    if any(not name for name in names):
        return "Every output column needs a name."
    folded = [name.casefold() for name in names]
    if len(set(folded)) != len(folded):
        return "Column names must be unique, ignoring capitalization."
    return None


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug or "field"


def build_phase3_dictionary(
    phase1_profile: dict | None,
    phase2_plan: dict | None,
) -> list[dict]:
    suggestions = []
    seen = set()
    source_names = [
        str(source.get("Source or dataset", "")).strip()
        for source in (phase2_plan or {}).get("sources", [])
        if str(source.get("Source or dataset", "")).strip()
    ]
    collection_method = str(
        (phase2_plan or {}).get("primary_collection_plan", "")
    ).strip()
    source_reference = ", ".join(source_names) or collection_method or (
        "Confirm against Phase 2 source audit."
    )

    def add_suggestion(name: str, meaning: str, source: str) -> None:
        candidate = _slug(name)
        original = candidate
        suffix = 2
        while candidate in seen:
            candidate = f"{original}_{suffix}"
            suffix += 1
        seen.add(candidate)
        suggestions.append(
            {
                "Field name": candidate,
                "What this field means": meaning,
                "Data type": "Text",
                "Required?": False,
                "Unit": "",
                "Example or allowed values": f"Source idea: {source}",
                "Source / collection method (draft)": source_reference,
            }
        )

    if phase1_profile:
        for entity in phase1_profile["problem_and_decision"]["entities"]:
            add_suggestion(
                f"entity_{entity}",
                f"Record the relevant {entity}; define exactly what one value represents.",
                "Phase 1 entity; confirm its operational definition.",
            )
        for metric in phase1_profile["success_metrics"]:
            if metric["KPI"]:
                add_suggestion(
                    f"metric_{metric['KPI']}",
                    f"Measure {metric['KPI']} as defined by the collection team.",
                    "Phase 1 KPI; confirm calculation, timing, and source.",
                )

    if not suggestions:
        suggestions.append(
            {
                "Field name": "",
                "What this field means": "",
                "Data type": "Text",
                "Required?": False,
                "Unit": "",
                "Example or allowed values": "",
                "Source / collection method (draft)": source_reference,
            }
        )
    return suggestions


def read_phase3_upload(file_bytes: bytes, filename: str) -> pd.DataFrame:
    lowered = filename.casefold()
    try:
        if lowered.endswith(".csv"):
            return pd.read_csv(BytesIO(file_bytes))
        if lowered.endswith(".xlsx"):
            return pd.read_excel(BytesIO(file_bytes), engine="openpyxl")
    except (
        ImportError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
        pd.errors.ParserError,
    ) as error:
        raise ValueError(f"Could not read the uploaded data: {error}") from error
    raise ValueError("Choose a CSV or .xlsx file for this structured-data pilot.")


def _valid_value_count(series: pd.Series, data_type: str) -> int:
    values = series.dropna().astype(str).str.strip()
    values = values[values.ne("")]
    if not len(values):
        return 0
    if data_type == "Number":
        return int(pd.to_numeric(values, errors="coerce").notna().sum())
    if data_type == "Date / time":
        return int(pd.to_datetime(values, errors="coerce", format="mixed").notna().sum())
    if data_type == "Yes / no":
        accepted = {"yes", "no", "true", "false", "1", "0"}
        return int(values.str.casefold().isin(accepted).sum())
    return len(values)


def _infer_type(series: pd.Series) -> str:
    values = series.dropna().astype(str).str.strip()
    values = values[values.ne("")]
    if values.empty:
        return "Unknown"
    if pd.to_numeric(values, errors="coerce").notna().mean() >= 0.9:
        return "Number"
    if pd.to_datetime(values, errors="coerce", format="mixed").notna().mean() >= 0.9:
        return "Date / time"
    if values.str.casefold().isin({"yes", "no", "true", "false", "1", "0"}).all():
        return "Yes / no"
    return "Category" if values.nunique() <= min(20, max(2, len(values) // 2)) else "Text"


def _numeric_outlier_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 4:
        return 0
    lower_quartile = numeric.quantile(0.25)
    upper_quartile = numeric.quantile(0.75)
    spread = upper_quartile - lower_quartile
    if spread == 0:
        return 0
    return int(
        ((numeric < lower_quartile - 1.5 * spread)
         | (numeric > upper_quartile + 1.5 * spread)).sum()
    )


def profile_collection_data(
    frame: pd.DataFrame,
    dictionary: list[dict],
    stage: str,
    baseline_columns: list[str] | None = None,
) -> dict:
    expected_names = [str(row["Field name"]).strip() for row in dictionary]
    name_error = _validate_field_names(expected_names)
    if name_error:
        raise ValueError(name_error)
    if stage not in {"pilot", "expanded"}:
        raise ValueError("Stage must be 'pilot' or 'expanded'.")

    data = frame.head(10).copy() if stage == "pilot" else frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    actual_names = list(data.columns)
    folded_actual = {column.casefold(): column for column in actual_names}
    expected_folded = {column.casefold(): column for column in expected_names}
    missing_columns = [
        name for name in expected_names if name.casefold() not in folded_actual
    ]
    unexpected_columns = [
        name for name in actual_names if name.casefold() not in expected_folded
    ]

    field_report = []
    for field in dictionary:
        name = str(field["Field name"]).strip()
        actual = folded_actual.get(name.casefold())
        if actual is None:
            field_report.append(
                {
                    "Field": name,
                    "Expected type": field["Data type"],
                    "Inferred type": "Unavailable",
                    "Rows": len(data),
                    "Missing (%)": None,
                    "Invalid non-empty values": None,
                    "IQR outliers": None,
                    "Status": "Missing column",
                }
            )
            continue
        column = data[actual]
        missing_count = int(column.isna().sum())
        blank_count = int(column.dropna().astype(str).str.strip().eq("").sum())
        missing_count += blank_count
        non_empty_count = len(column.dropna()) - blank_count
        invalid_count = non_empty_count - _valid_value_count(
            column, field["Data type"]
        )
        required = bool(field.get("Required?"))
        status = "Review"
        if required and missing_count:
            status = "Required values missing"
        elif invalid_count:
            status = "Type/value mismatch"
        elif not missing_count:
            status = "Looks consistent"
        field_report.append(
            {
                "Field": name,
                "Expected type": field["Data type"],
                "Inferred type": _infer_type(column),
                "Rows": len(data),
                "Missing (%)": round(missing_count / len(data) * 100, 2)
                if len(data)
                else 0,
                "Invalid non-empty values": invalid_count,
                "IQR outliers": _numeric_outlier_count(column)
                if field["Data type"] == "Number"
                else None,
                "Status": status,
            }
        )

    baseline_columns = baseline_columns or []
    schema_matches_baseline = (
        {column.casefold() for column in actual_names}
        == {column.casefold() for column in baseline_columns}
        if stage == "expanded" and baseline_columns
        else None
    )
    minimum_rows = 10 if stage == "pilot" else 20
    checks = {
        f"At least {minimum_rows} {'pilot' if stage == 'pilot' else 'expanded'} rows": (
            len(data) >= minimum_rows
        ),
        "All expected fields are present": not missing_columns,
        "No unexpected columns": not unexpected_columns,
        "Column schema matches the pilot baseline": (
            schema_matches_baseline is not False
        ),
        "Required values and data types reviewed": not any(
            row["Status"] in {"Required values missing", "Type/value mismatch", "Missing column"}
            for row in field_report
        ),
    }

    return {
        "stage": stage,
        "rows_reviewed": len(data),
        "columns_found": actual_names,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "blank_rows": int(data.isna().all(axis=1).sum()),
        "schema_matches_baseline": schema_matches_baseline,
        "field_report": field_report,
        "checks": checks,
        "ready_for_next_step": all(checks.values()),
        "notice": (
            "The pilot report checks up to the first 10 rows."
            if stage == "pilot"
            else "This is a quality preflight only; it does not append or ingest data."
        ),
    }


def render_collection_preparation() -> None:
    st.subheader("Phase 3: Collection & preparation")
    st.write(
        "Review a starter field guide informed by Phases 1 and 2, then validate a "
        "small structured-data pilot before checking an expanded file."
    )
    phase1 = st.session_state.get("phase1_diagnostic_profile")
    phase2 = st.session_state.get("phase2_sourcing_plan")
    if phase1 and phase2 and phase2.get("phase1_context") is None:
        st.info(
            "The saved Phase 2 plan predates or was created without the current "
            "Phase 1 profile. Save Phase 2 again if you want its report linked to Phase 1."
        )
    dictionary_default = build_phase3_dictionary(phase1, phase2)
    st.caption(
        "Suggestions derived from the diagnostic are drafts. Review definitions, "
        "types, units, source links, and required status with the people who will "
        "collect the data."
    )
    dictionary_frame = st.data_editor(
        pd.DataFrame(dictionary_default, columns=FIELD_COLUMNS),
        key="phase3_dictionary_editor",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            "Data type": st.column_config.SelectboxColumn(
                "Data type", options=DATA_TYPES, required=True
            ),
            "Required?": st.column_config.CheckboxColumn("Required?"),
        },
    )
    dictionary = dictionary_frame.to_dict("records")
    field_names = [str(row.get("Field name", "")).strip() for row in dictionary]
    schema_error = _validate_field_names(field_names) if field_names else (
        "Add at least one field."
    )
    if st.button(
        "Save Phase 3 field guide",
        type="primary",
        key="phase3_save_dictionary",
        disabled=bool(schema_error),
    ):
        st.session_state["phase3_dictionary"] = dictionary
        st.session_state.pop("phase3_pilot_baseline", None)
    if schema_error:
        st.error(schema_error)

    saved_dictionary = st.session_state.get("phase3_dictionary")
    if not saved_dictionary:
        st.info("Save the reviewed field guide before validating a pilot file.")
        return

    st.download_button(
        "Download blank collection template (CSV)",
        pd.DataFrame(columns=[
            str(field["Field name"]).strip() for field in saved_dictionary
        ]).to_csv(index=False).encode("utf-8-sig"),
        file_name="phase3_collection_template.csv",
        mime="text/csv",
        key="phase3_download_template",
    )
    st.download_button(
        "Download field guide (CSV)",
        pd.DataFrame(saved_dictionary, columns=FIELD_COLUMNS)
        .to_csv(index=False)
        .encode("utf-8-sig"),
        file_name="phase3_field_guide.csv",
        mime="text/csv",
        key="phase3_download_guide",
    )

    st.markdown("**Optional: inspect document or image archives**")
    st.caption(
        "Upload a ZIP to create a file manifest. This extracts selectable text "
        "from TXT/MD/PDF and reads image metadata; it does not run OCR, classify "
        "content, or alter the source files. Review extracted text before sharing."
    )
    from data_preparation import inspect_document_archive, inspect_image_archive

    document_archive = st.file_uploader(
        "Text/PDF archive (ZIP)",
        type=["zip"],
        key="phase3_document_archive",
    )
    if document_archive:
        try:
            manifest = inspect_document_archive(document_archive.getvalue())
            st.dataframe(manifest, hide_index=True, use_container_width=True)
            st.download_button(
                "Download document manifest (CSV)",
                manifest.to_csv(index=False).encode("utf-8-sig"),
                file_name="phase3_document_manifest.csv",
                mime="text/csv",
                key="phase3_download_document_manifest",
            )
        except ValueError as error:
            st.error(str(error))

    image_archive = st.file_uploader(
        "Image archive (ZIP)",
        type=["zip"],
        key="phase3_image_archive",
    )
    if image_archive:
        try:
            manifest = inspect_image_archive(image_archive.getvalue())
            st.dataframe(manifest, hide_index=True, use_container_width=True)
            st.download_button(
                "Download image manifest (CSV)",
                manifest.to_csv(index=False).encode("utf-8-sig"),
                file_name="phase3_image_manifest.csv",
                mime="text/csv",
                key="phase3_download_image_manifest",
            )
        except ValueError as error:
            st.error(str(error))

    stage = st.radio(
        "Validation stage",
        ["10-row pilot", "Expanded data (20+ rows)"],
        horizontal=True,
        key="phase3_stage",
    )
    stage_code = "pilot" if stage == "10-row pilot" else "expanded"
    if stage_code == "expanded" and not st.session_state.get("phase3_pilot_baseline"):
        st.warning(
            "Save a pilot baseline first. The expanded file is compared with its "
            "field names; this check does not authorize or perform bulk appending."
        )
    uploaded = st.file_uploader(
        "Upload the CSV or Excel file for this stage",
        type=["csv", "xlsx"],
        key="phase3_upload",
    )
    if not uploaded:
        st.caption(
            "The 10-row stage reports on at most the first 10 data rows. The "
            "expanded stage recommends 20 or more rows and checks schema consistency."
        )
        return
    try:
        frame = read_phase3_upload(uploaded.getvalue(), uploaded.name)
        baseline = st.session_state.get("phase3_pilot_baseline", {})
        report = profile_collection_data(
            frame,
            saved_dictionary,
            stage_code,
            baseline_columns=baseline.get("columns"),
        )
    except ValueError as error:
        st.error(str(error))
        return

    if stage_code == "expanded" and not baseline:
        report["checks"]["Column schema matches the pilot baseline"] = False
        report["ready_for_next_step"] = False
    st.write(
        f"Rows reviewed: **{report['rows_reviewed']:,}** · "
        f"exact duplicate rows: **{report['exact_duplicate_rows']:,}** · "
        f"blank rows: **{report['blank_rows']:,}**"
    )
    st.dataframe(
        pd.DataFrame(report["field_report"]),
        hide_index=True,
        use_container_width=True,
    )
    if report["missing_columns"]:
        st.error("Missing fields: " + ", ".join(report["missing_columns"]))
    if report["unexpected_columns"]:
        st.warning("Unexpected fields: " + ", ".join(report["unexpected_columns"]))
    st.caption(report["notice"])

    if stage_code == "pilot":
        if st.button(
            "Save pilot schema baseline",
            key="phase3_save_pilot",
            disabled=report["rows_reviewed"] < 10
            or bool(report["missing_columns"])
            or bool(report["unexpected_columns"]),
        ):
            st.session_state["phase3_pilot_baseline"] = {
                "columns": report["columns_found"],
                "profile": report,
            }
            st.success("Pilot field names saved for the expanded-stage comparison.")
    elif report["ready_for_next_step"]:
        st.success(
            "Preflight checks passed. Review any quality issues and decide manually "
            "before using or appending this data."
        )
    else:
        st.warning("Resolve the failed checks before treating this file as ready.")

    st.download_button(
        "Download quality baseline report (JSON)",
        json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name=f"phase3_{stage_code}_quality_report.json",
        mime="application/json",
        key=f"phase3_download_quality_{stage_code}",
    )
    st.download_button(
        "Download uploaded data as CSV",
        frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"phase3_{stage_code}_review_copy.csv",
        mime="text/csv",
        key=f"phase3_download_copy_{stage_code}",
    )
