from html import escape
import hashlib
from io import StringIO
import json
import math
import os

import pandas as pd
import requests
import streamlit as st

BUSINESS_RESEARCH_API = (
    os.getenv("AGENT_API_URL", "http://localhost:8000").rstrip("/")
    + "/business-research-chat"
)


def build_record_guide(plan: dict) -> str:
    profile = plan["profile"]
    business = str(profile.get("business", "") or "").strip() or "Your business"
    focus = profile.get("focus_areas", [])
    lines = [
        "# Your simple business record keeper",
        "",
        f"**Business:** {business}",
        "",
        f"**Your main goal:** {profile.get('main_goal') or 'Get a clearer picture'}",
        "",
        f"**Who helps with the work:** {profile.get('team') or 'Not provided'}",
        "",
        (
            f"**A normal workday:** {profile['normal_day']}\n\n"
            if profile.get("normal_day")
            else ""
        ),
        (
            f"**What you already write down:** {profile['current_records']}\n\n"
            if profile.get("current_records")
            else ""
        ),
        "## What to write down each day",
        "",
        "Use one row for each business day. Write things down at a time that fits "
        "your routine. Use the same units each time. For money, use the same currency "
        "and write numbers without currency signs.",
        "",
        "| Column | What to write |",
        "|---|---|",
    ]
    lines.extend(
        f"| {field['name']} | {field['meaning']} |"
        for field in plan["daily_fields"]
    )
    if focus:
        lines.extend(["", "## What these records will help you understand", ""])
        lines.extend(f"- {area}" for area in focus)
    if plan["trackers"]:
        lines.extend(["", "## Extra sheets for the things you want to check", ""])
        for tracker in plan["trackers"]:
            lines.extend(
                [
                    f"### {tracker['title']}",
                    "",
                    tracker["purpose"],
                    "",
                    "| Column | What to write |",
                    "|---|---|",
                ]
            )
            lines.extend(
                f"| {field['name']} | {field['meaning']} |"
                for field in tracker["fields"]
            )
            if tracker["key"] == "supplier_purchases":
                lines.extend(
                    [
                        "",
                        "To compare prices fairly, compare the same item from the "
                        "same unit (for example, price per kg). Divide total paid "
                        "by quantity; do not compare different pack sizes. Use this "
                        "sheet for purchase detail so you do not count the same "
                        "purchase twice when reviewing spending.",
                    ]
                )
    lines.extend(
        [
            "",
            "## Start small",
            "",
            "1. Use the example rows to see how the sheet works, then start with the blank sheet.",
            "2. Record 5 to 10 real entries first. Check that the columns make sense for your day.",
            "3. If they do, keep going for 2 to 4 weeks. Try to write things down at the same time each day.",
            "4. Upload your filled-in daily sheet here for a simple check. The check can spot blanks, repeated dates, and numbers that do not look like numbers; it cannot prove the records are true.",
            "",
            "These sheets help you see patterns. They are not a replacement for required accounting, tax, or legal records. Do not put customer names or private details in the sheet.",
        ]
    )
    return "\n".join(lines) + "\n"


def sheet_csv(fields: list[dict], examples: list[list] | None = None) -> bytes:
    frame = pd.DataFrame(examples or [], columns=[field["name"] for field in fields])
    return frame.to_csv(index=False).encode("utf-8-sig")


def printable_daily_sheet(plan: dict) -> str:
    fields = plan["daily_fields"]
    headers = "".join(f"<th>{escape(field['name'])}</th>" for field in fields)
    blank_rows = "".join(
        "<tr>" + "".join("<td>&nbsp;</td>" for _ in fields) + "</tr>"
        for _ in range(10)
    )
    example_rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in plan["daily_examples"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Daily business record sheet</title>
<style>
body {{ font: 14px Arial, sans-serif; margin: 24px; }}
h1 {{ font-size: 22px; }}
p {{ margin: 8px 0 18px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0 24px; }}
th, td {{ border: 1px solid #555; padding: 8px; text-align: left; }}
th {{ background: #eee; }}
.blank td {{ height: 32px; }}
@media print {{ body {{ margin: 10mm; }} }}
@page {{ size: landscape; margin: 10mm; }}
</style>
</head>
<body>
<h1>Daily business record sheet</h1>
<p>One row per day. Use the same currency. Enter amounts as numbers without commas or currency signs; write 0 when the amount was zero.</p>
<table><thead><tr>{headers}</tr></thead><tbody class="blank">{blank_rows}</tbody></table>
<h2>Examples only - do not count these as your records</h2>
<table><thead><tr>{headers}</tr></thead><tbody>{example_rows}</tbody></table>
</body>
</html>"""


def _column_map(frame: pd.DataFrame) -> dict[str, str]:
    return {
        str(column).strip().casefold(): str(column)
        for column in frame.columns
    }


def review_daily_records(frame: pd.DataFrame, plan: dict) -> dict:
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    data = data.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all")
    columns = _column_map(data)
    sample_rows_removed = 0
    notes_column = columns.get("notes")
    if notes_column:
        sample_rows = (
            data[notes_column]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq("example only")
            .fillna(False)
        )
        sample_rows_removed = int(sample_rows.sum())
        data = data.loc[~sample_rows].copy()
        columns = _column_map(data)
    fields = plan["daily_fields"]
    missing_columns = [
        field["name"]
        for field in fields
        if field["required"] and field["name"].casefold() not in columns
    ]
    optional_columns_missing = [
        field["name"]
        for field in fields
        if not field["required"] and field["name"].casefold() not in columns
    ]
    expected_names = {field["name"].casefold() for field in fields}
    unexpected_columns = [
        str(column) for column in data.columns
        if str(column).casefold() not in expected_names
    ]

    checks = []
    date_values = None
    money_totals = {}
    for field in fields:
        name = field["name"]
        actual = columns.get(name.casefold())
        if actual is None:
            continue
        values = data[actual]
        blank = values.isna()
        if field["kind"] == "Date":
            parsed = pd.to_datetime(values, errors="coerce", format="mixed")
            invalid = int((~blank & parsed.isna()).sum())
            missing = int(blank.sum())
            date_values = parsed
        elif field["kind"] in {"Money", "Number"}:
            numeric = pd.to_numeric(values, errors="coerce")
            invalid = int((~blank & numeric.isna()).sum())
            missing = int(blank.sum())
            negative = int((numeric < 0).fillna(False).sum())
            if field["kind"] == "Money":
                money_totals[name] = float(numeric.sum())
        else:
            invalid = 0
            missing = int(blank.sum())
            negative = 0
        checks.append(
            {
                "Field": name,
                "Blank entries": missing,
                "Invalid entries": invalid,
                "Negative amounts to check": negative if field["kind"] in {"Money", "Number"} else 0,
            }
        )

    duplicate_dates = 0
    if date_values is not None:
        valid_dates = date_values.dropna()
        duplicate_dates = int(valid_dates.duplicated(keep=False).sum())
    required_issues = sum(
        item["Blank entries"] + item["Invalid entries"]
        for item in checks
        if next(
            field["required"]
            for field in fields
            if field["name"] == item["Field"]
        )
    )
    ready = (
        len(data) > 0
        and not missing_columns
        and required_issues == 0
        and duplicate_dates == 0
    )
    return {
        "rows_reviewed": len(data),
        "sample_rows_removed": sample_rows_removed,
        "missing_columns": missing_columns,
        "optional_columns_missing": optional_columns_missing,
        "unexpected_columns": unexpected_columns,
        "field_checks": checks,
        "duplicate_dates": duplicate_dates,
        "money_totals": money_totals,
        "ready_for_next_step": ready,
        "practice_entries_reached": len(data) >= 5,
    }


def _render_tracker_downloads(plan: dict) -> None:
    for tracker in plan["trackers"]:
        with st.expander(tracker["title"]):
            st.write(tracker["purpose"])
            st.download_button(
                f"Download {tracker['title'].casefold()} with examples",
                sheet_csv(tracker["fields"], tracker["examples"]),
                file_name=f"{tracker['key']}_examples.csv",
                mime="text/csv",
                key=f"record_download_{tracker['key']}_examples",
            )
            st.download_button(
                f"Download blank {tracker['title'].casefold()}",
                sheet_csv(tracker["fields"]),
                file_name=f"{tracker['key']}_blank.csv",
                mime="text/csv",
                key=f"record_download_{tracker['key']}_blank",
            )


def _render_daily_collection(plan: dict) -> None:
    st.markdown("### Start collecting your data")
    st.write(
        "Use information you can check in your normal work, such as a sales book, "
        "receipts, or a daily count. Do not guess missing values; leave optional "
        "fields blank. Start with a few entries and adjust the sheet if it is hard "
        "to use."
    )
    st.caption(
        "Entries are kept in this app session and are not sent to Gemini. Download "
        "the CSV to keep a copy."
    )

    signature = hashlib.sha256(
        json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    records_key = f"business_daily_records_{signature}"
    record_fields = plan["daily_fields"]
    field_values = {}
    with st.form(f"business_daily_entry_{signature}"):
        columns = st.columns(2)
        for index, field in enumerate(record_fields):
            with columns[index % 2]:
                key = f"business_daily_entry_{signature}_{index}"
                if field["kind"] == "Date":
                    field_values[field["name"]] = st.date_input(
                        field["name"],
                        help=field["meaning"],
                        key=key,
                    )
                else:
                    field_values[field["name"]] = st.text_input(
                        f"{field['name']} ({field['kind']})",
                        help=field["meaning"],
                        key=key,
                    )
        submitted = st.form_submit_button("Save this daily entry", type="primary")

    if submitted:
        row = {}
        errors = []
        for field in record_fields:
            name = field["name"]
            value = field_values[name]
            if field["kind"] == "Date":
                row[name] = value.isoformat()
                continue
            text = str(value).strip()
            if not text:
                if field["required"]:
                    errors.append(f"{name} is required.")
                row[name] = ""
                continue
            if field["kind"] in {"Money", "Number"}:
                try:
                    number = float(text)
                except ValueError:
                    errors.append(f"{name} must be a number.")
                    continue
                if not math.isfinite(number):
                    errors.append(f"{name} must be a finite number.")
                    continue
                row[name] = number
            else:
                row[name] = text
        if errors:
            st.error("Please check this entry: " + " ".join(errors))
        else:
            st.session_state.setdefault(records_key, []).append(row)
            st.success("Entry saved.")

    records = st.session_state.get(records_key, [])
    if not records:
        return
    records_frame = pd.DataFrame(
        records,
        columns=[field["name"] for field in record_fields],
    )
    st.write(f"Entries collected: **{len(records):,}**")
    st.dataframe(records_frame, hide_index=True, use_container_width=True)
    st.download_button(
        "Download collected entries (CSV)",
        records_frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="daily_business_records.csv",
        mime="text/csv",
        key=f"business_daily_records_download_{signature}",
    )
    if len(records) < 5:
        st.info("Collect a few more entries, then check whether the fields are useful.")
    else:
        st.success(
            "You have at least five entries. Review them for blanks or mistakes, "
            "then keep collecting for 2 to 4 weeks if the fields still make sense."
        )


def _request_business_research(history: list[dict], finalize: bool) -> dict:
    response = requests.post(
        BUSINESS_RESEARCH_API,
        json={
            "history": history[-20:],
            "finalize": finalize,
            "current_plan": st.session_state.get("business_record_plan"),
        },
        timeout=(5, 180),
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
        raise ValueError("The business research response must be a JSON object.")
    if (
        not isinstance(body.get("message"), str)
        or not body["message"].strip()
        or not isinstance(body.get("ready"), bool)
    ):
        raise ValueError("The business research response is missing its message or status.")
    if body["ready"] and not isinstance(body.get("plan"), dict):
        raise ValueError("The completed response did not include a record plan.")
    return body


def _send_business_message(message: str, finalize: bool = False) -> bool:
    history = st.session_state.setdefault("business_research_history", [])
    history.append({"role": "user", "content": message})
    st.session_state["business_research_history"] = _retain_business_context(history)
    try:
        result = _request_business_research(
            st.session_state["business_research_history"],
            finalize,
        )
        history = st.session_state["business_research_history"]
        history.append({"role": "assistant", "content": result["message"]})
        st.session_state["business_research_history"] = _retain_business_context(history)
        if result["ready"]:
            st.session_state["business_record_plan"] = result["plan"]
        return True
    except requests.Timeout:
        st.error(
            "Gemini took too long to respond. Your message is kept here; check the "
            "backend and Gemini configuration, then send another message to retry."
        )
    except requests.RequestException as error:
        st.error(f"Could not reach Gemini through the backend: {error}")
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Could not read Gemini's business research response: {error}")
    return False


def _retain_business_context(history: list[dict]) -> list[dict]:
    if len(history) <= 20:
        return history
    return [history[0], *history[-19:]]


def _business_intake_message(
    business: str,
    offer: str,
    goal: str,
    routine: str,
    current_records: str,
) -> str:
    answers = (
        ("Business", business),
        ("What you sell or do", offer),
        ("What you want to improve", goal),
        ("How the work usually goes", routine),
        ("What you already write down", current_records),
    )
    return "\n".join(
        f"{label}: {answer.strip()}"
        for label, answer in answers
        if answer.strip()
    )


def render_business_record_keeper() -> None:
    st.subheader("Understand your business and choose what to track")
    st.write(
        "First share a little about your business. Gemini will use that context to "
        "surface useful questions you may not have considered, explain relevant "
        "general ideas, and help you decide what small set of records could answer them."
    )
    st.caption(
        "Industry explanations come from the model's general knowledge, not live "
        "web research or verified local market information."
    )
    st.info(
        "Messages in this conversation are sent to Google Gemini through the configured "
        "backend. Avoid customer names, passwords, or other private details. Any CSV "
        "you upload for checking is reviewed by this app and is not sent to Gemini."
    )

    history = st.session_state.get("business_research_history", [])
    plan = st.session_state.get("business_record_plan")
    if history or plan:
        if st.button("Start a new business conversation", key="business_research_reset"):
            st.session_state.pop("business_research_history", None)
            st.session_state.pop("business_record_plan", None)
            st.rerun()

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if not history:
        with st.form("business_research_intake"):
            business = st.text_input(
                "What is your business called? (Optional)",
                max_chars=200,
            )
            offer = st.text_area(
                "What do you sell or do?",
                max_chars=1000,
                placeholder="For example, I run a small shop selling household goods.",
            )
            goal = st.text_area(
                "What would you most like to understand or improve?",
                max_chars=1000,
                placeholder="For example, I want to know why some weeks bring in less money.",
            )
            routine = st.text_area(
                "How does the work usually happen?",
                max_chars=1000,
                placeholder="What are the main steps in a normal day or order?",
            )
            current_records = st.text_area(
                "What do you already write down, if anything?",
                max_chars=1000,
                placeholder="For example, sales in a notebook or purchases on receipts.",
            )
            submitted = st.form_submit_button(
                "Share this and start the conversation",
                type="primary",
            )
        if submitted:
            intake = _business_intake_message(
                business,
                offer,
                goal,
                routine,
                current_records,
            )
            if not intake:
                st.error("Share at least one detail about your business to continue.")
            elif _send_business_message(intake):
                st.rerun()
        st.caption(
            "A few rough notes are enough. The assistant will ask about details "
            "that could change what is useful to collect."
        )
        return

    question = st.chat_input(
        "Answer, explore your industry, or ask about your plan...",
        key="business_research_chat_input",
    )
    if question and _send_business_message(question.strip()):
        st.rerun()
    if history and not plan and st.button(
        "Create a starter plan now",
        type="primary",
        key="business_research_finalize",
    ):
        if _send_business_message(
            "Please make a useful starter plan now. Mark anything you do not know as an assumption.",
            finalize=True,
        ):
            st.rerun()

    plan = st.session_state.get("business_record_plan")
    if not plan:
        return

    st.markdown("### Your tailored data collection plan")
    guide = build_record_guide(plan)
    st.markdown(guide)
    st.download_button(
        "Download your simple guide",
        guide.encode("utf-8"),
        file_name="my_business_record_keeper.md",
        mime="text/markdown",
        key="business_record_guide_download",
    )
    st.download_button(
        "Download daily sheet with examples",
        sheet_csv(plan["daily_fields"], plan["daily_examples"]),
        file_name="daily_business_record_examples.csv",
        mime="text/csv",
        key="business_record_examples_download",
    )
    st.download_button(
        "Download blank daily sheet",
        sheet_csv(plan["daily_fields"]),
        file_name="daily_business_record_blank.csv",
        mime="text/csv",
        key="business_record_blank_download",
    )
    st.download_button(
        "Download print-friendly daily sheet",
        printable_daily_sheet(plan).encode("utf-8"),
        file_name="daily_business_record_print.html",
        mime="text/html",
        key="business_record_print_download",
    )
    _render_tracker_downloads(plan)

    _render_daily_collection(plan)

    st.markdown("### Check your records")
    st.write(
        "After 5 to 10 entries, upload your filled-in daily sheet. This check looks "
        "for missing columns, blank or unclear numbers, and repeated dates."
    )
    uploaded = st.file_uploader(
        "Choose your filled-in daily sheet (CSV)",
        type=["csv"],
        key="business_record_review_upload",
    )
    if not uploaded:
        return
    try:
        records = pd.read_csv(StringIO(uploaded.getvalue().decode("utf-8-sig")))
        report = review_daily_records(records, plan)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Could not read that sheet: {error}")
        return
    st.write(f"Entries checked: **{report['rows_reviewed']}**")
    if report["sample_rows_removed"]:
        st.info(
            f"Skipped {report['sample_rows_removed']} example-only row(s); "
            "they are not counted as your records."
        )
    st.dataframe(pd.DataFrame(report["field_checks"]), hide_index=True, use_container_width=True)
    if report["missing_columns"]:
        st.error("Missing columns: " + ", ".join(report["missing_columns"]))
    if report["unexpected_columns"]:
        st.warning("Extra columns: " + ", ".join(report["unexpected_columns"]))
    negative_fields = [
        item["Field"]
        for item in report["field_checks"]
        if item["Negative amounts to check"]
    ]
    if negative_fields:
        st.warning(
            "Check negative amounts in: " + ", ".join(negative_fields)
            + ". They may be refunds or typing mistakes."
        )
    if report["duplicate_dates"]:
        st.warning(
            f"{report['duplicate_dates']} row(s) share a date. This sheet is meant "
            "to have one row per day; combine same-day entries if that suits your business."
        )
    if report["money_totals"]:
        st.caption("Recorded money totals by column (not a profit calculation):")
        money_totals = pd.DataFrame(
            [
                {"Money field": name, "Recorded total": total}
                for name, total in report["money_totals"].items()
            ]
        )
        st.dataframe(money_totals, hide_index=True, use_container_width=True)
    if report["practice_entries_reached"]:
        st.success(
            "You have enough entries for the first practice check. If the columns "
            "make sense, keep recording for 2 to 4 weeks to see patterns."
        )
    else:
        st.info("Keep going until you have about 5 to 10 entries for your practice check.")
    if report["ready_for_next_step"]:
        st.caption(
            "The basic checks passed. This does not confirm that amounts match your "
            "cash, receipts, or bank records; compare those yourself."
        )
    else:
        st.warning(
            "Review the issues above and fix missing or unclear entries before "
            "using these records to make decisions."
        )
