"""Read-only diagnostic leads derived from a dataset profile."""

import hashlib
import math

import streamlit as st


_QUALITY_GUIDANCE = {
    "missing_values": (
        "Missing values may be expected, unrecorded, or not applicable; the profile "
        "cannot tell which.",
        "What does a blank mean in this field, and does missingness cluster by a "
        "relevant group or time period?",
        "Confirm the business meaning before filling or removing missing values.",
    ),
    "mixed_types": (
        "Different stored types can make comparisons or calculations inconsistent, "
        "but may represent valid distinctions.",
        "Do the different types represent the same business concept in different "
        "formats, or are distinct concepts mixed together?",
        "Inspect examples and field definitions before standardizing values.",
    ),
    "non_finite_numeric": (
        "Infinite numeric values can distort calculations; the profile does not "
        "identify how they were produced.",
        "Were these values created by a calculation, used as a special marker, or "
        "present in the source?",
        "Trace the affected field to its source or calculation before replacing values.",
    ),
    "surrounding_whitespace": (
        "Extra spaces can split equivalent labels into separate categories, unless "
        "spacing is meaningful in this field.",
        "Should leading or trailing spaces distinguish values in this field?",
        "Check whether trimming would merge labels that should remain distinct.",
    ),
    "exact_duplicate_rows": (
        "Repeated rows may be duplicate records or valid repeated events; the profile "
        "cannot infer the intended business key.",
        "Can the same event legitimately appear more than once, and what identifies "
        "a unique record?",
        "Confirm the record grain and business key before removing duplicates.",
    ),
    "zero_variance": (
        "A constant field cannot distinguish records in this dataset; it may still "
        "be an intentional attribute.",
        "Is this field expected to vary for the records and period included?",
        "Check the field definition and source coverage before excluding it.",
    ),
}


def build_post_analysis_diagnostics(profile: dict) -> list[dict]:
    """Translate profile summaries into reviewable, non-causal diagnostic leads."""
    if not isinstance(profile, dict):
        raise TypeError("Diagnostics require a structured dataset profile.")

    diagnostics = []
    quality = profile.get("data_quality")
    if isinstance(quality, dict):
        findings = quality.get("quality_findings", [])
        if isinstance(findings, list):
            for index, finding in enumerate(findings):
                if not isinstance(finding, dict):
                    continue
                rule = str(finding.get("rule", ""))
                interpretation, question, next_step = _QUALITY_GUIDANCE.get(
                    rule,
                    (
                        "This profile signal is a reason to check the data against "
                        "how it is collected and used.",
                        "Could this pattern be expected in the process that produced "
                        "these records?",
                        "Verify the signal against the source and agreed business rules.",
                    ),
                )
                column = finding.get("column")
                title = finding.get("summary")
                if not isinstance(title, str) or not title.strip():
                    title = "Profile-based data quality signal"
                signal = finding.get("evidence")
                if not isinstance(signal, str) or not signal.strip():
                    signal = title
                identity = finding.get("id")
                if not isinstance(identity, str) or not identity:
                    identity = f"{rule}:{column or index}"
                diagnostics.append(
                    {
                        "id": identity,
                        "columns": [column] if isinstance(column, str) else [],
                        "category": str(finding.get("dimension") or "Data quality"),
                        "severity": str(finding.get("severity") or "Review").title(),
                        "title": title,
                        "signal": signal,
                        "interpretation": interpretation,
                        "question": question,
                        "next_step": str(
                            finding.get("recommendation") or next_step
                        ),
                        "source": "Deterministic profile check",
                    }
                )

    numeric_stats = profile.get("numeric_stats")
    if isinstance(numeric_stats, dict):
        for column, stats in numeric_stats.items():
            if not isinstance(stats, dict):
                continue
            count = stats.get("outlier_count")
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                continue
            diagnostics.append(
                {
                    "id": f"iqr_outliers:{column}",
                    "columns": [str(column)],
                    "category": "Distribution",
                    "severity": "Review",
                    "title": f"Potential extreme values in {column}",
                    "signal": (
                        f"{count:,} value(s) fall outside the profile's 1.5 × IQR "
                        "screen."
                    ),
                    "interpretation": (
                        "An IQR flag identifies values that differ from the observed "
                        "distribution; it does not mean they are errors."
                    ),
                    "question": (
                        "Are these legitimate peaks or exceptions, or could they "
                        "reflect a recording or calculation issue?"
                    ),
                    "next_step": (
                        "Compare flagged values with their source and relevant "
                        "business context before changing them."
                    ),
                    "source": "1.5 × IQR distribution screen",
                }
            )

    dynamics = profile.get("feature_dynamics")
    if isinstance(dynamics, dict):
        pairs = dynamics.get("high_correlation_pairs", [])
        if isinstance(pairs, list):
            for index, pair in enumerate(pairs):
                if not isinstance(pair, dict):
                    continue
                left = pair.get("column_1")
                right = pair.get("column_2")
                correlation = pair.get("correlation")
                pair_count = pair.get("pair_count")
                if (
                    not isinstance(left, str)
                    or not isinstance(right, str)
                    or not isinstance(correlation, (int, float))
                    or isinstance(correlation, bool)
                    or not math.isfinite(correlation)
                ):
                    continue
                if not isinstance(pair_count, int) or isinstance(pair_count, bool):
                    continue
                diagnostics.append(
                    {
                        "id": f"correlation:{index}:{left}:{right}",
                        "columns": [left, right],
                        "category": "Relationship",
                        "severity": "Review",
                        "title": f"Fields move together: {left} and {right}",
                        "signal": (
                            f"Pearson correlation {correlation:.2f} across "
                            f"{pair_count:,} paired records."
                        ),
                        "interpretation": (
                            "These numeric fields varied together in the profiled "
                            "records. This does not establish cause or explain why "
                            "they are related."
                        ),
                        "question": (
                            "Do these fields measure separate things, or is one "
                            "derived from or recorded alongside the other?"
                        ),
                        "next_step": (
                            "Check field definitions and calculations; compare relevant "
                            "groups or periods if the data supports it."
                        ),
                        "source": "Pearson correlation profile",
                    }
                )

    return diagnostics


def render_supporting_profile_signals(
    profile: dict,
    dataset_signature: str = "profile",
) -> None:
    """Render concise, deterministic profile signals for human review."""
    diagnostics = build_post_analysis_diagnostics(profile)
    metadata = profile.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    dynamics = profile.get("feature_dynamics")
    dynamics = dynamics if isinstance(dynamics, dict) else {}
    signature = (
        dataset_signature if isinstance(dataset_signature, str) else "profile"
    )
    row_count = metadata.get("row_count", 0)
    column_count = metadata.get("column_count", 0)
    row_count = row_count if isinstance(row_count, int) else 0
    column_count = column_count if isinstance(column_count, int) else 0

    st.write(
        "These supporting signals use profile metadata, not raw rows. Review them "
        "as leads to validate, not confirmed defects, root causes, or business "
        "outcomes."
    )
    st.caption(
        "Review choices are kept only in this Streamlit session. No data is changed "
        "by this step."
    )
    summary = st.columns(4)
    summary[0].metric("Records profiled", f"{row_count:,}")
    summary[1].metric("Fields profiled", f"{column_count:,}")
    summary[2].metric("Signals to review", f"{len(diagnostics):,}")
    summary[3].metric(
        "Correlated pairs",
        len(dynamics.get("high_correlation_pairs", []))
        if isinstance(dynamics.get("high_correlation_pairs", []), list)
        else 0,
    )

    if not diagnostics:
        st.success(
            "The available profile did not surface these diagnostic signals. "
            "That does not confirm the data is accurate or that business risks are absent."
        )
        return

    st.subheader("Profile-based diagnostic leads")
    limit = min(len(diagnostics), 10)
    if len(diagnostics) > 10:
        options = sorted({min(value, len(diagnostics)) for value in (10, 25, 50, 100)})
        if len(options) > 1:
            limit = st.select_slider(
                "Signals to display",
                options=options,
                value=options[0],
                key=f"diagnostic_limit_{signature[:16]}",
            )

    for item in diagnostics[:limit]:
        with st.expander(
            f"{item['severity']} · {item['title']}",
            expanded=False,
        ):
            st.markdown(f"**Profile evidence:** {item['signal']}")
            st.markdown(f"**What this may indicate:** {item['interpretation']}")
            st.markdown(f"**Question to validate:** {item['question']}")
            st.markdown(f"**Suggested check:** {item['next_step']}")
            st.caption(f"Source: {item['source']} · Category: {item['category']}")
            review_hash = hashlib.sha256(
                f"{signature}:{item['id']}".encode("utf-8")
            ).hexdigest()[:16]
            st.radio(
                "Review status",
                ("Not reviewed", "Relevant", "Not relevant"),
                horizontal=True,
                key=f"diagnostic_review_{review_hash}",
            )
    if limit < len(diagnostics):
        st.caption(
            f"Showing {limit:,} of {len(diagnostics):,} signals. Increase the display "
            "limit above to review more."
        )
