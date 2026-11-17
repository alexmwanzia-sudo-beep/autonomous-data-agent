
from io import BytesIO
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import zipfile

import pandas as pd
import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from diagnostic_discovery import render_diagnostic_discovery
from source_strategy import render_source_strategy

API_BASE_URL = os.getenv("AGENT_API_URL", "http://localhost:8000").rstrip("/")
FIELD_COLUMNS = [
    "Field name",
    "What this field means",
    "Data type",
    "Required?",
    "Unit",
    "Example or allowed values",
]
DATA_TYPES = ["Text", "Number", "Date / time", "Category", "Yes / no"]
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
MAX_ARCHIVE_EXTRACTED_CHARACTERS = 1_000_000
MAX_ARCHIVE_FILES = 10_000
MAX_RESEARCH_CONTEXT_CHARACTERS = 12_000
SUPPORTED_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
SUPPORTED_DOCUMENT_TYPES = {".txt", ".md", ".pdf"}


class ResearchServiceError(RuntimeError):
    """An HTTP error returned by the research service."""


def _validated_archive(archive_bytes: bytes) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(BytesIO(archive_bytes))
    except (OSError, zipfile.BadZipFile) as error:
        raise ValueError("Choose a valid ZIP archive.") from error
    if len(archive.infolist()) > MAX_ARCHIVE_FILES:
        archive.close()
        raise ValueError(f"ZIP archive exceeds the {MAX_ARCHIVE_FILES}-file inspection limit.")
    for member in archive.infolist():
        path = member.filename
        parts = PurePosixPath(path).parts
        if (
            path.startswith(("/", "\\"))
            or "\\" in path
            or re.match(r"^[A-Za-z]:", path)
            or ".." in parts
        ):
            archive.close()
            raise ValueError(f"Archive contains an unsafe file path: {path}")
    return archive


def _archive_label(path: str) -> str:
    parent = PurePosixPath(path).parent.name
    return "" if parent in {"", "."} else parent


def inspect_image_archive(
    archive_bytes: bytes,
    infer_parent_labels: bool = True,
) -> pd.DataFrame:
    archive = _validated_archive(archive_bytes)
    rows = []
    image_infos = [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and PurePosixPath(info.filename).suffix.casefold() in SUPPORTED_IMAGE_TYPES
    ]
    if not image_infos:
        archive.close()
        raise ValueError("No supported image files were found in the ZIP archive.")

    hashes = []
    for info in image_infos:
        inferred = _archive_label(info.filename) if infer_parent_labels else ""
        row = {
            "file_name": info.filename,
            "image_status": "Ready",
            "inferred_label": inferred,
            "label": inferred,
            "width": None,
            "height": None,
            "is_duplicate": False,
            "image_note": "",
        }
        if info.file_size > MAX_IMAGE_BYTES:
            row["image_status"] = "Too large to inspect"
            row["image_note"] = (
                f"File exceeds the {MAX_IMAGE_BYTES}-byte inspection limit."
            )
            hashes.append(None)
            rows.append(row)
            continue
        try:
            content = archive.read(info)
            with Image.open(BytesIO(content)) as image:
                row["width"], row["height"] = image.size
            hashes.append(hashlib.sha256(content).hexdigest())
        except (OSError, UnidentifiedImageError, ValueError) as error:
            row["image_status"] = "Unreadable image"
            row["image_note"] = f"Image could not be inspected: {error}"
            hashes.append(None)
        rows.append(row)

    duplicate_hashes = {
        digest
        for digest in hashes
        if digest is not None and hashes.count(digest) > 1
    }
    for row, digest in zip(rows, hashes):
        row["is_duplicate"] = digest in duplicate_hashes if digest else False
    archive.close()
    return pd.DataFrame(rows)


def inspect_document_archive(
    archive_bytes: bytes,
    infer_parent_labels: bool = True,
) -> pd.DataFrame:
    archive = _validated_archive(archive_bytes)
    document_infos = [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and PurePosixPath(info.filename).suffix.casefold() in SUPPORTED_DOCUMENT_TYPES
    ]
    if not document_infos:
        archive.close()
        raise ValueError("No supported text or PDF documents were found in the ZIP.")

    rows = []
    content_hashes = []
    remaining_characters = MAX_ARCHIVE_EXTRACTED_CHARACTERS
    for info in document_infos:
        extension = PurePosixPath(info.filename).suffix.casefold().lstrip(".")
        row = {
            "file_name": info.filename,
            "status": "Ready",
            "label": _archive_label(info.filename) if infer_parent_labels else "",
            "extracted_text": "",
            "is_duplicate": False,
            "file_type": extension,
            "page_count": None,
            "note": "",
        }
        if remaining_characters <= 0:
            row["status"] = "Extraction limit reached"
            content_hashes.append(None)
            rows.append(row)
            continue
        if info.file_size > MAX_DOCUMENT_BYTES:
            row["status"] = "Document too large"
            row["note"] = (
                f"File exceeds the {MAX_DOCUMENT_BYTES}-byte extraction limit."
            )
            content_hashes.append(None)
            rows.append(row)
            continue
        try:
            content = archive.read(info)
            if extension == "pdf":
                reader = PdfReader(BytesIO(content), strict=False)
                row["page_count"] = len(reader.pages)
                text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                if not text:
                    row["status"] = "No selectable text"
                    row["note"] = (
                        "This PDF may be scanned; OCR is not performed. "
                        "A human-reviewed transcription is needed."
                    )
            else:
                text = content.decode("utf-8-sig")
            full_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            content_hashes.append(full_hash if text else None)
            if len(text) > remaining_characters:
                row["extracted_text"] = text[:remaining_characters]
                row["note"] = "Extracted text was shortened at the archive inspection limit."
                remaining_characters = 0
            elif row["status"] == "Ready":
                row["extracted_text"] = text
                remaining_characters -= len(text)
            elif text:
                row["extracted_text"] = text[:remaining_characters]
                remaining_characters -= len(row["extracted_text"])
        except (
            UnicodeDecodeError,
            OSError,
            ValueError,
            KeyError,
            PdfReadError,
        ) as error:
            row["status"] = "Unreadable document"
            row["note"] = f"Document could not be read: {error}"
            content_hashes.append(None)
        rows.append(row)

    duplicate_hashes = {
        digest
        for digest in content_hashes
        if digest is not None and content_hashes.count(digest) > 1
    }
    for row, digest in zip(rows, content_hashes):
        row["is_duplicate"] = digest in duplicate_hashes if digest else False
    archive.close()
    return pd.DataFrame(rows)


def request_collection_research(
    problem: str,
    history: list[dict[str, str]],
    context: str = "",
) -> dict:
    payload = {
        "problem": problem,
        "history": history,
    }
    if context:
        payload["context"] = context
    response = requests.post(
        f"{API_BASE_URL}/collection-research-chat",
        json=payload,
        timeout=(5, 45),
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        try:
            response_body = response.json()
        except ValueError:
            response_body = {}
        detail = (
            response_body.get("detail")
            if isinstance(response_body, dict)
            else None
        )
        if not isinstance(detail, str) or not detail.strip():
            detail = response.reason or "The service could not complete the request."
        raise ResearchServiceError(
            f"Research service returned HTTP {response.status_code}: {detail}"
        ) from error
    result = response.json()
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("message"), str)
        or not result["message"].strip()
        or not isinstance(result.get("ready"), bool)
    ):
        raise ValueError("The research service returned an invalid response.")
    return {
        "message": result["message"].strip(),
        "ready": result["ready"],
    }


def build_collection_research_context(
    phase1_profile: dict | None,
    phase2_plan: dict | None,
) -> str:
    """Select business planning details for an explicitly opted-in AI request."""
    context = {}
    if phase1_profile:
        context["phase1_diagnostic"] = {
            key: phase1_profile.get(key)
            for key in (
                "business_context",
                "problem_and_decision",
                "success_metrics",
                "records_and_evidence",
                "constraints",
                "decision_criteria",
            )
            if phase1_profile.get(key)
        }
    if phase2_plan:
        context["phase2_source_audit"] = {
            key: phase2_plan.get(key)
            for key in (
                "sources",
                "primary_collection_plan",
                "sharing_barriers",
                "privacy_requirements",
                "fallback_strategy",
                "handling_protocol",
            )
            if phase2_plan.get(key)
        }
    if not context:
        return ""
    serialized = json.dumps(context, ensure_ascii=False)
    if len(serialized) > MAX_RESEARCH_CONTEXT_CHARACTERS:
        raise ValueError(
            "The saved diagnostic and source audit exceed the research context "
            f"limit of {MAX_RESEARCH_CONTEXT_CHARACTERS:,} characters. Shorten "
            "the source notes before including them."
        )
    return serialized


def format_research_brief(
    research_question: str,
    messages: list[dict[str, str]],
) -> str:
    """Create a portable Markdown brief that preserves the research context."""
    transcript = []
    for message in messages:
        role = message.get("role", "").strip().casefold()
        content = message.get("content", "").strip()
        if not content or role not in {"user", "assistant"}:
            continue
        heading = "Researcher" if role == "user" else "Research assistant"
        transcript.append(f"### {heading}\n\n{content}")
    return (
        "# Research and Data Collection Brief\n\n"
        f"## Original research question\n\n{research_question.strip()}\n\n"
        "## Conversation and recommendations\n\n"
        + "\n\n".join(transcript)
        + "\n"
    )


def suggest_column_names(columns) -> list[str]:
    names = []
    used = set()
    for position, column in enumerate(columns, start=1):
        base = "" if column is None or pd.isna(column) else str(column).strip()
        base = base or f"column_{position}"
        candidate = base
        suffix = 2
        while candidate.casefold() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate.casefold())
        names.append(candidate)
    return names


def validate_column_names(columns) -> str | None:
    cleaned = [str(column).strip() for column in columns]
    if any(not column for column in cleaned):
        return "Every output column needs a name."
    folded = [column.casefold() for column in cleaned]
    if len(set(folded)) != len(folded):
        return "Column names must be unique, ignoring capitalization."
    return None


def read_uploaded_raw(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
    delimiter: str = ",",
    encoding: str = "Auto-detect",
) -> tuple[pd.DataFrame, str]:
    extension = os.path.splitext(filename)[1].casefold()
    if extension == ".xlsx":
        try:
            frame = pd.read_excel(
                BytesIO(file_bytes),
                sheet_name=sheet_name,
                header=None,
                dtype=object,
                engine="openpyxl",
            )
        except (ImportError, ValueError, OSError) as error:
            raise ValueError(f"Could not read this Excel sheet: {error}") from error
        return frame, "Excel workbook"
    if extension != ".csv":
        raise ValueError("Choose a CSV or .xlsx Excel workbook.")

    candidates = (
        ["utf-8-sig", "cp1252", "latin-1"]
        if encoding == "Auto-detect"
        else [encoding]
    )
    decode_errors = []
    for candidate in candidates:
        try:
            frame = pd.read_csv(
                BytesIO(file_bytes),
                sep=delimiter,
                header=None,
                dtype=object,
                encoding=candidate,
                keep_default_na=True,
            )
            return frame, candidate
        except UnicodeDecodeError as error:
            decode_errors.append(f"{candidate}: {error}")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
            raise ValueError(f"Could not read this CSV: {error}") from error
    raise ValueError(
        "The file could not be decoded with the selected options. "
        "Try UTF-8 or Windows-1252."
        + (f" Details: {decode_errors[-1]}" if decode_errors else "")
    )


def prepare_table(
    frame: pd.DataFrame,
    output_columns: list[str],
    remove_empty_rows: bool,
    remove_empty_columns: bool,
    remove_duplicate_rows: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    if len(output_columns) != frame.shape[1]:
        raise ValueError("Provide one output name for each data column.")
    name_error = validate_column_names(output_columns)
    if name_error:
        raise ValueError(name_error)

    prepared = frame.copy()
    prepared.columns = [str(column).strip() for column in output_columns]
    removed_empty_columns = 0
    removed_empty_rows = 0
    removed_duplicate_rows = 0
    if remove_empty_columns:
        empty_columns = prepared.isna().all(axis=0)
        removed_empty_columns = int(empty_columns.sum())
        prepared = prepared.loc[:, ~empty_columns]
    if remove_empty_rows:
        empty_rows = prepared.isna().all(axis=1)
        removed_empty_rows = int(empty_rows.sum())
        prepared = prepared.loc[~empty_rows]
    if remove_duplicate_rows:
        duplicates = prepared.duplicated(keep="first")
        removed_duplicate_rows = int(duplicates.sum())
        prepared = prepared.loc[~duplicates]
    if prepared.shape[1] == 0:
        raise ValueError("The prepared table has no columns with data.")
    return prepared.reset_index(drop=True), {
        "empty_rows": removed_empty_rows,
        "empty_columns": removed_empty_columns,
        "duplicate_rows": removed_duplicate_rows,
    }


def _render_collection_planning() -> None:
    st.subheader("Plan what to collect")
    st.write(
        "Describe what you are trying to understand. You can explore the question "
        "with the research assistant before deciding what information to collect."
    )
    goal = st.text_area(
        "What do you want to understand?",
        key="prep_collection_goal",
        placeholder="For example: understand which factors are linked to late deliveries.",
        max_chars=1000,
    )
    st.markdown("**Explore your research question with the assistant**")
    st.write(
        "Discuss what you are trying to learn. The assistant will ask follow-up "
        "questions, then recommend the kinds of evidence and data that could help. "
        "That might be interviews, observations, documents, measurements, records, "
        "or a combination—not necessarily a spreadsheet. It can suggest source "
        "leads to verify, but it does not search the web or verify providers."
    )
    include_context = st.checkbox(
        "Include my saved Phase 1 diagnostic and Phase 2 source audit",
        value=False,
        disabled=not (
            st.session_state.get("phase1_diagnostic_profile")
            or st.session_state.get("phase2_sourcing_plan")
        ),
        key="prep_research_include_context",
        help=(
            "When enabled, these saved planning notes are sent to the configured "
            "AI provider with your question. Uploaded datasets are not included."
        ),
    )
    research_context = ""
    context_error = None
    if include_context:
        try:
            research_context = build_collection_research_context(
                st.session_state.get("phase1_diagnostic_profile"),
                st.session_state.get("phase2_sourcing_plan"),
            )
        except ValueError as error:
            context_error = str(error)
            st.error(context_error)
    research_signature = json.dumps(
        [goal.strip(), research_context],
        ensure_ascii=False,
    )
    if st.session_state.get("prep_research_signature") != research_signature:
        st.session_state.pop("prep_research_messages", None)
        st.session_state.pop("prep_research_ready", None)
    if st.button(
        "Start research conversation",
        type="primary",
        key="prep_research_start",
        disabled=not goal.strip() or context_error is not None,
    ):
        try:
            with st.spinner("Thinking about a useful first question..."):
                result = request_collection_research(
                    goal.strip(),
                    [],
                    research_context,
                )
            st.session_state["prep_research_messages"] = [
                {"role": "user", "content": goal.strip()},
                {"role": "assistant", "content": result["message"]},
            ]
            st.session_state["prep_research_ready"] = result["ready"]
            st.session_state["prep_research_signature"] = research_signature
        except requests.Timeout:
            st.error(
                "The research assistant timed out. Check that the backend is "
                "running and its model/API configuration is valid, then try again."
            )
        except ResearchServiceError as error:
            st.error(str(error))
            st.caption(
                "The backend was reached, but its AI provider request failed. "
                "Check the backend terminal for the provider error details."
            )
        except requests.RequestException as error:
            st.error(f"Could not reach the research assistant: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not read the research assistant's response: {error}")

    research_messages = st.session_state.get("prep_research_messages", [])
    if research_messages and st.session_state.get("prep_research_signature") == research_signature:
        for message in research_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        if st.session_state.get("prep_research_ready"):
            st.success("The assistant has summarized its current data and evidence recommendations.")
            research_brief = format_research_brief(
                goal.strip(),
                research_messages,
            )
            st.download_button(
                "Download research brief (Markdown)",
                research_brief.encode("utf-8"),
                file_name="research_data_brief.md",
                mime="text/markdown",
                key="prep_download_research_plan",
            )
            st.caption(
                "The conversation can continue. Verify recommendations with relevant "
                "experts and check consent, privacy, access, and local requirements."
            )
        follow_up = st.chat_input(
            "Answer the assistant or ask a follow-up question",
            key="prep_research_chat_input",
        )
        if follow_up:
            updated_history = research_messages + [
                {"role": "user", "content": follow_up.strip()}
            ]
            try:
                with st.spinner("Considering your answer..."):
                    result = request_collection_research(
                        goal.strip(),
                        updated_history,
                        research_context,
                    )
                st.session_state["prep_research_messages"] = updated_history + [
                    {"role": "assistant", "content": result["message"]}
                ]
                st.session_state["prep_research_ready"] = result["ready"]
                st.rerun()
            except requests.Timeout:
                st.error(
                    "The research assistant timed out. Check that the backend is "
                    "running and its model/API configuration is valid, then try again."
                )
            except ResearchServiceError as error:
                st.error(str(error))
                st.caption(
                    "The backend was reached, but its AI provider request failed. "
                    "Check the backend terminal for the provider error details."
                )
            except requests.RequestException as error:
                st.error(f"Could not reach the research assistant: {error}")
            except (KeyError, TypeError, ValueError) as error:
                st.error(f"Could not read the research assistant's response: {error}")
    else:
        st.caption(
            "When there is enough context, the assistant will summarize what to "
            "collect, why it matters, and practical ways to gather it."
        )
    with st.expander("Optional: create a structured data-entry template (CSV)"):
        st.caption(
            "Use this only if a row-and-column format suits your research. Other "
            "projects may need interviews, observations, documents, images, or other evidence."
        )
        st.markdown("**Describe the fields you plan to collect**")
        initial_dictionary = pd.DataFrame(
            [{
                "Field name": "",
                "What this field means": "",
                "Data type": DATA_TYPES[0],
                "Required?": False,
                "Unit": "",
                "Example or allowed values": "",
            }],
            columns=FIELD_COLUMNS,
        )
        dictionary = st.data_editor(
            initial_dictionary,
            key="prep_collection_dictionary",
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            column_config={
                "Data type": st.column_config.SelectboxColumn(
                    "Data type",
                    options=DATA_TYPES,
                    required=True,
                ),
                "Required?": st.column_config.CheckboxColumn("Required?"),
            },
        )
        field_names = [
            str(value).strip()
            for value in dictionary["Field name"].tolist()
            if pd.notna(value) and str(value).strip()
        ]
        dictionary_complete = (
            len(field_names) == len(dictionary)
            and validate_column_names(field_names) is None
        )
        if dictionary_complete and field_names:
            template = pd.DataFrame(columns=field_names).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download blank data-entry template (CSV)",
                template,
                file_name="data_collection_template.csv",
                mime="text/csv",
                key="prep_download_template",
            )
            st.download_button(
                "Download field guide (CSV)",
                dictionary.to_csv(index=False).encode("utf-8-sig"),
                file_name="data_dictionary.csv",
                mime="text/csv",
                key="prep_download_dictionary",
            )
        else:
            st.info("Add a name for every field before downloading the templates.")

        with st.expander("Collection checklist"):
            st.markdown(
                "- Give each field one clear meaning; record units such as dollars or kilograms.\n"
                "- Agree on date formats and allowed category values before collection.\n"
                "- Use a consistent way to record unknown or unanswered values.\n"
                "- Avoid collecting names, contact details, or other personal information "
                "unless it is necessary and authorized.\n"
                "- Check that the data covers the people, places, and time period relevant "
                "to your question."
            )


def _render_file_preparation() -> None:
    st.subheader("Prepare an existing spreadsheet")
    st.write(
        "Upload a CSV or Excel workbook to inspect its layout, choose the sheet and "
        "header row, and make a reviewable working copy. Your original upload is not changed."
    )
    uploaded_file = st.file_uploader(
        "Choose a CSV or .xlsx file",
        type=["csv", "xlsx"],
        key="prep_upload",
    )
    if uploaded_file is None:
        st.info("Choose a file to inspect its sheets, headings, and common formatting issues.")
        return

    file_bytes = uploaded_file.getvalue()
    file_signature = hashlib.sha256(file_bytes).hexdigest()
    filename = uploaded_file.name
    extension = os.path.splitext(filename)[1].casefold()
    sheet_name = None
    if extension == ".xlsx":
        try:
            workbook = pd.ExcelFile(BytesIO(file_bytes), engine="openpyxl")
            sheet_names = workbook.sheet_names
        except (ImportError, ValueError, OSError) as error:
            st.error(f"Could not open this Excel workbook: {error}")
            return
        sheet_name = st.selectbox(
            "Choose the sheet containing your data",
            sheet_names,
            key=f"prep_sheet_{file_signature[:12]}",
        )

    delimiter = ","
    encoding = "Auto-detect"
    if extension == ".csv":
        options = {
            "Comma (,)" : ",",
            "Semicolon (;)" : ";",
            "Tab": "\t",
            "Pipe (|)": "|",
        }
        delimiter_label = st.selectbox(
            "Values separated by",
            list(options),
            key=f"prep_delimiter_{file_signature[:12]}",
        )
        delimiter = options[delimiter_label]
        encoding = st.selectbox(
            "Text encoding",
            ["Auto-detect", "utf-8-sig", "cp1252", "latin-1"],
            key=f"prep_encoding_{file_signature[:12]}",
        )

    try:
        raw, detected_encoding = read_uploaded_raw(
            file_bytes,
            filename,
            sheet_name=sheet_name,
            delimiter=delimiter,
            encoding=encoding,
        )
    except ValueError as error:
        st.error(str(error))
        return
    if raw.empty or raw.shape[1] == 0:
        st.warning("This file or sheet has no data to prepare.")
        return

    st.caption(
        f"Loaded {raw.shape[0]:,} rows by {raw.shape[1]:,} columns"
        + (f" · read as {detected_encoding}" if extension == ".csv" else "")
    )
    preview_limit = min(20, len(raw))
    preview = raw.head(preview_limit).copy()
    preview.insert(0, "Source row", range(1, preview_limit + 1))
    st.markdown("**Preview before choosing the headings**")
    st.dataframe(preview, hide_index=True, use_container_width=True)

    header_row = st.number_input(
        "Which row contains the column names?",
        min_value=1,
        max_value=max(1, len(raw)),
        value=1,
        step=1,
        key=f"prep_header_{file_signature[:12]}",
        help="Use the preview's Source row number. Rows above it are treated as notes or title text.",
    )
    header_values = raw.iloc[int(header_row) - 1].tolist()
    output_names = suggest_column_names(header_values)
    body = raw.iloc[int(header_row):].copy().reset_index(drop=True)
    body.columns = output_names

    st.markdown("**Review the column names**")
    names_editor = st.data_editor(
        pd.DataFrame({
            "Current heading": [str(value) for value in header_values],
            "Use this column name": output_names,
        }),
        key=f"prep_column_names_{file_signature[:12]}_{int(header_row)}",
        hide_index=True,
        use_container_width=True,
        disabled=["Current heading"],
        column_config={
            "Use this column name": st.column_config.TextColumn(
                "Use this column name",
                required=True,
            )
        },
    )
    final_names = names_editor["Use this column name"].astype(str).tolist()
    header_error = validate_column_names(final_names)
    if header_error:
        st.error(header_error)
        return
    body.columns = [name.strip() for name in final_names]

    empty_rows = int(body.isna().all(axis=1).sum())
    empty_columns = int(body.isna().all(axis=0).sum())
    duplicate_rows = int(body.duplicated().sum()) if len(body.columns) else 0
    missing_columns = [
        (column, float(body[column].isna().mean() * 100))
        for column in body.columns
        if body[column].isna().any()
    ]
    st.markdown("**Things to review**")
    st.write(
        f"Completely blank rows: **{empty_rows:,}** · "
        f"completely blank columns: **{empty_columns:,}** · "
        f"exact duplicate rows: **{duplicate_rows:,}**"
    )
    if missing_columns:
        missing_frame = pd.DataFrame(
            [
                {"Column": column, "Missing values (%)": round(percent, 2)}
                for column, percent in missing_columns
            ]
        ).sort_values("Missing values (%)", ascending=False)
        st.dataframe(missing_frame, hide_index=True, use_container_width=True)
        st.caption(
            "A missing value may be expected. Check with the person who collected "
            "the data before filling or removing it."
        )
    else:
        st.success("No missing values found in the data rows.")

    remove_empty_rows = st.checkbox(
        f"Remove completely blank rows ({empty_rows:,})",
        value=True,
        key=f"prep_remove_empty_rows_{file_signature[:12]}",
    )
    remove_empty_columns = st.checkbox(
        f"Remove completely blank columns ({empty_columns:,})",
        value=True,
        key=f"prep_remove_empty_columns_{file_signature[:12]}",
    )
    remove_duplicate_rows = st.checkbox(
        f"Remove exact duplicate rows ({duplicate_rows:,})",
        value=False,
        key=f"prep_remove_duplicates_{file_signature[:12]}",
        help="Leave unchecked unless duplicate records are not meaningful in your data.",
    )
    preparation_signature = (
        file_signature,
        sheet_name,
        delimiter,
        encoding,
        int(header_row),
        tuple(final_names),
        remove_empty_rows,
        remove_empty_columns,
        remove_duplicate_rows,
    )
    if st.button(
        "Create prepared working copy",
        type="primary",
        key=f"prep_create_{file_signature[:12]}",
    ):
        try:
            prepared, removed = prepare_table(
                body,
                final_names,
                remove_empty_rows,
                remove_empty_columns,
                remove_duplicate_rows,
            )
            st.session_state["prep_prepared_frame"] = prepared
            st.session_state["prep_prepared_signature"] = preparation_signature
            st.session_state["prep_removed_counts"] = removed
        except ValueError as error:
            st.error(f"Could not prepare this file: {error}")

    if st.session_state.get("prep_prepared_signature") == preparation_signature:
        prepared = st.session_state["prep_prepared_frame"]
        removed = st.session_state["prep_removed_counts"]
        st.success(
            f"Working copy ready: {len(prepared):,} rows and "
            f"{len(prepared.columns):,} columns."
        )
        st.caption(
            f"Removed {removed['empty_rows']:,} blank rows, "
            f"{removed['empty_columns']:,} blank columns, and "
            f"{removed['duplicate_rows']:,} exact duplicate rows."
        )
        st.dataframe(prepared.head(100), hide_index=True, use_container_width=True)
        st.download_button(
            "Download prepared data (CSV)",
            prepared.to_csv(index=False).encode("utf-8-sig"),
            file_name="prepared_data.csv",
            mime="text/csv",
            key=f"prep_download_data_{file_signature[:12]}",
        )
        st.info(
            "This working copy is separate from Analysis. To keep the existing "
            "Analysis workflow unchanged, download this CSV and upload it there "
            "when you are ready."
        )


def _render_collection_guide() -> None:
    diagnostic_tab, sourcing_tab, preparation_tab, planning_tab = st.tabs(
        [
            "Phase 1: Diagnostic discovery",
            "Phase 2: Sourcing strategy",
            "Phase 3: Collection & preparation",
            "Research assistant & collection planning",
        ]
    )
    with diagnostic_tab:
        render_diagnostic_discovery()
    with sourcing_tab:
        render_source_strategy()
    with preparation_tab:
        from collection_preparation import render_collection_preparation

        render_collection_preparation()
    with planning_tab:
        _render_collection_planning()


def render_data_preparation() -> None:
    st.header("Data Collection & Preparation")
    st.write(
        "Plan consistent data collection, create a field guide and blank template, "
        "or prepare a separate working copy of an existing spreadsheet."
    )
    st.warning(
        "This module is independent of Analysis: it will not replace or modify any "
        "dataset already loaded there."
    )
    collection_tab, preparation_tab = st.tabs(
        ["Plan collection & download templates", "Prepare an existing file"]
    )
    with collection_tab:
        _render_collection_guide()
    with preparation_tab:
        _render_file_preparation()
