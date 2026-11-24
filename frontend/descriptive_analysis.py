"""Interactive, aggregate-only descriptive analysis and narrative generation."""

import math

import pandas as pd
import requests
import streamlit as st

from analysis_recommendations import parse_analysis_dates


_AGGREGATIONS = {"Sum": "sum", "Mean": "mean", "Median": "median"}
_FREQUENCIES = {
    "Day": "D",
    "Week": "W-SUN",
    "Month": "M",
    "Quarter": "Q",
    "Year": "Y",
}
_MAX_PERIODS = 36
_MAX_SEGMENTS = 10


def _number(value: object) -> float | int | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return int(result) if result.is_integer() else result


def _aggregate(values: pd.Series, aggregation: str) -> float:
    if aggregation == "Count rows":
        return float(len(values))
    return float(getattr(values, _AGGREGATIONS[aggregation])())


def _format_value(value: object) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.4g}"
    return str(value)


def _internal_column(columns, name: str) -> str:
    column = f"__descriptive_{name}__"
    while column in columns:
        column = f"_{column}"
    return column


def descriptive_date_columns(dataset: pd.DataFrame, profile: dict) -> list[str]:
    candidates = set()
    datetime_stats = profile.get("datetime_stats", {})
    if isinstance(datetime_stats, dict):
        candidates.update(datetime_stats)
    semantic = profile.get("semantic_inference", {})
    if isinstance(semantic, dict):
        hidden_datetimes = semantic.get("hidden_datetimes", [])
        if isinstance(hidden_datetimes, list):
            candidates.update(
                name for name in hidden_datetimes if isinstance(name, str)
            )
    for column in dataset.columns:
        parsed = parse_analysis_dates(dataset[column], str(column))
        non_missing = dataset[column].notna()
        if non_missing.any() and (
            parsed[non_missing].notna().mean() >= 0.8
        ):
            candidates.add(str(column))
    return [
        str(column)
        for column in dataset.columns
        if str(column) in candidates
    ]


def descriptive_group_columns(
    dataset: pd.DataFrame,
    excluded_columns: set[str],
    date_columns: set[str],
) -> list[str]:
    candidates = []
    for column in dataset.columns:
        name = str(column)
        if name in excluded_columns or name in date_columns:
            continue
        series = dataset[column]
        is_group_type = (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or pd.api.types.is_bool_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or (
                pd.api.types.is_numeric_dtype(series.dtype)
                and not pd.api.types.is_complex_dtype(series.dtype)
                and series.nunique(dropna=True) <= 20
            )
        )
        if is_group_type and 2 <= series.nunique(dropna=True) <= 20:
            candidates.append(name)
    return candidates


def build_descriptive_summary(
    dataset: pd.DataFrame,
    *,
    metric_column: str | None,
    aggregation: str,
    date_column: str | None = None,
    frequency: str = "Month",
    group_columns: list[str] | None = None,
    field_context: dict[str, dict] | None = None,
) -> dict:
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("Descriptive analysis requires a non-empty dataset.")
    source_columns = set(dataset.columns)
    value_field = _internal_column(source_columns, "value")
    timestamp_field = _internal_column(source_columns, "timestamp")
    period_field = _internal_column(source_columns, "period")
    calendar_date_field = _internal_column(source_columns, "calendar_date")
    weekday_field = _internal_column(source_columns, "weekday")
    calendar_month_field = _internal_column(source_columns, "calendar_month")
    if aggregation not in {"Count rows", *_AGGREGATIONS}:
        raise ValueError("Choose Count rows, Sum, Mean, or Median.")
    if aggregation == "Count rows":
        metric_column = None
        values = pd.Series(1.0, index=dataset.index)
    else:
        if metric_column not in dataset.columns:
            raise ValueError("Choose a numeric measure for this aggregation.")
        if (
            not pd.api.types.is_numeric_dtype(dataset[metric_column].dtype)
            or pd.api.types.is_bool_dtype(dataset[metric_column].dtype)
            or pd.api.types.is_complex_dtype(dataset[metric_column].dtype)
        ):
            raise ValueError("The selected measure must be a real numeric field.")
        values = pd.to_numeric(dataset[metric_column], errors="coerce")
        values = values.replace([float("inf"), float("-inf")], pd.NA)

    group_columns = group_columns or []
    if len(group_columns) > 2 or len(set(group_columns)) != len(group_columns):
        raise ValueError("Choose no more than two different grouping fields.")
    unknown_columns = set(group_columns).difference(dataset.columns)
    if unknown_columns:
        raise ValueError("A selected grouping field is not in the dataset.")
    group_aliases = {
        column: _internal_column(source_columns, f"group_{index}")
        for index, column in enumerate(group_columns)
    }
    group_fields = [group_aliases[column] for column in group_columns]
    if date_column is not None and date_column not in dataset.columns:
        raise ValueError("The selected date field is not in the dataset.")
    if date_column is not None and frequency not in _FREQUENCIES:
        raise ValueError("Choose a supported time frequency.")

    frame = pd.DataFrame(
        {value_field: values.to_numpy()},
        index=pd.RangeIndex(len(dataset)),
    )
    valid_values = frame[value_field].notna()
    frame = frame.loc[valid_values].copy()
    if date_column is not None:
        timestamps = parse_analysis_dates(
            dataset[date_column].reset_index(drop=True),
            date_column,
        )
        frame[timestamp_field] = timestamps.loc[frame.index].dt.tz_convert(None)
        frame = frame.dropna(subset=[timestamp_field])
    for column in group_columns:
        frame[column] = (
            dataset[column].reset_index(drop=True).loc[frame.index]
            .astype("string")
            .fillna("(Missing)")
        )
        frame[group_aliases[column]] = frame.pop(column)
    if frame.empty:
        raise ValueError("No valid measure values are available for this summary.")

    raw_values = frame[value_field]
    overall_value = _aggregate(raw_values, aggregation)
    field_context = field_context or {}
    metric_info = field_context.get(metric_column or "", {})
    overview = {
        "dataset_rows": int(len(dataset)),
        "records_in_summary": int(len(frame)),
        "metric": metric_column or "Rows",
        "aggregation": aggregation,
        "unit": metric_info.get("unit") if isinstance(metric_info, dict) else None,
        "overall_value": _number(overall_value),
        "mean": _number(raw_values.mean()) if metric_column else None,
        "median": _number(raw_values.median()) if metric_column else None,
        "minimum": _number(raw_values.min()) if metric_column else None,
        "maximum": _number(raw_values.max()) if metric_column else None,
        "date_field": date_column,
        "date_start": None,
        "date_end": None,
        "group_fields": group_columns,
        "field_descriptions": {
            column: str(field_context.get(column, {}).get("description", ""))
            for column in ([metric_column] if metric_column else []) + group_columns
            if isinstance(field_context.get(column), dict)
            and field_context[column].get("description")
        },
    }

    period_points = []
    period_comparison = None
    seasonality = {"day_of_week": [], "month_of_year": []}
    if date_column is not None:
        timestamp = frame[timestamp_field]
        overview["date_start"] = timestamp.min().isoformat()
        overview["date_end"] = timestamp.max().isoformat()
        period_frequency = _FREQUENCIES[frequency]
        frame[period_field] = timestamp.dt.to_period(period_frequency).astype(str)
        period_values = frame.groupby(period_field, sort=True)[value_field].agg(
            _AGGREGATIONS.get(aggregation, "sum")
        )
        period_points = [
            {"period": str(period), "value": _number(value)}
            for period, value in period_values.tail(_MAX_PERIODS).items()
        ]
        if len(period_values) >= 2:
            first_period, last_period = period_values.index[0], period_values.index[-1]
            first_value = float(period_values.iloc[0])
            last_value = float(period_values.iloc[-1])
            change = last_value - first_value
            period_comparison = {
                "first_period": str(first_period),
                "first_value": _number(first_value),
                "last_period": str(last_period),
                "last_value": _number(last_value),
                "absolute_change": _number(change),
                "percentage_change": (
                    _number(change / abs(first_value) * 100)
                    if first_value != 0
                    else None
                ),
                "period_count": int(len(period_values)),
            }

        daily = (
            frame.assign(**{calendar_date_field: timestamp.dt.normalize()})
            .groupby(calendar_date_field, sort=True)[value_field]
            .agg(_AGGREGATIONS.get(aggregation, "sum"))
            .rename("value")
            .reset_index()
        )
        observed_weeks = daily[calendar_date_field].dt.to_period("W-SUN").nunique()
        if observed_weeks >= 8:
            daily[weekday_field] = daily[calendar_date_field].dt.day_name()
            weekday_summary = (
                daily.groupby(weekday_field, sort=False)["value"]
                .agg(["mean", "count"])
                .reindex(
                    [
                        "Monday", "Tuesday", "Wednesday", "Thursday",
                        "Friday", "Saturday", "Sunday",
                    ]
                )
                .dropna()
            )
            seasonality["day_of_week"] = [
                {
                    "period": str(day),
                    "average_value_per_day": _number(row["mean"]),
                    "observed_days": int(row["count"]),
                }
                for day, row in weekday_summary.iterrows()
            ]

        monthly = (
            frame.assign(**{calendar_month_field: timestamp.dt.to_period("M")})
            .groupby(calendar_month_field, sort=True)[value_field]
            .agg(_AGGREGATIONS.get(aggregation, "sum"))
        )
        if len(monthly) >= 24:
            month_names = monthly.index.to_timestamp().month_name()
            monthly_summary = (
                pd.DataFrame({"month": month_names, "value": monthly.to_numpy()})
                .groupby("month", sort=False)["value"]
                .agg(["mean", "count"])
                .reindex(
                    [
                        "January", "February", "March", "April", "May", "June",
                        "July", "August", "September", "October", "November",
                        "December",
                    ]
                )
                .dropna()
            )
            seasonality["month_of_year"] = [
                {
                    "period": str(month),
                    "average_value_per_month": _number(row["mean"]),
                    "observed_months": int(row["count"]),
                }
                for month, row in monthly_summary.iterrows()
            ]

        if group_columns and len(period_values) >= 2:
            segment_periods = (
                frame.groupby([period_field, *group_fields], observed=True)[value_field]
                .agg(_AGGREGATIONS.get(aggregation, "sum"))
                .rename("value")
                .reset_index()
            )
            previous_period, current_period = period_values.index[-2:]
            previous = segment_periods.loc[
                segment_periods[period_field] == previous_period
            ].drop(columns=period_field)
            current = segment_periods.loc[
                segment_periods[period_field] == current_period
            ].drop(columns=period_field)
            changes = previous.merge(
                current,
                on=group_fields,
                how="outer",
                suffixes=("_previous", "_current"),
            ).fillna({"value_previous": 0, "value_current": 0})
            changes["change"] = changes["value_current"] - changes["value_previous"]
            changes["_absolute_change"] = changes["change"].abs()
            changes = changes.sort_values(
                "_absolute_change",
                ascending=False,
                kind="stable",
            ).head(_MAX_SEGMENTS)
            period_comparison = period_comparison or {}
            period_comparison["segment_changes"] = [
                {
                    "dimensions": {
                        column: str(row[group_aliases[column]])
                        for column in group_columns
                    },
                    "previous_value": _number(row["value_previous"]),
                    "current_value": _number(row["value_current"]),
                    "absolute_change": _number(row["change"]),
                }
                for _, row in changes.iterrows()
            ]

    segments = []
    if group_columns:
        grouped = (
            frame.groupby(group_fields, observed=True, dropna=False)[value_field]
            .agg([("value", lambda values: _aggregate(values, aggregation)), ("records", "size")])
            .reset_index()
            .sort_values("value", ascending=False, kind="stable")
            .head(_MAX_SEGMENTS)
        )
        segments = [
            {
                "dimensions": {
                    column: str(row[group_aliases[column]])
                    for column in group_columns
                },
                "value": _number(row["value"]),
                "records": int(row["records"]),
            }
            for _, row in grouped.iterrows()
        ]

    return {
        "overview": overview,
        "time_series": {
            "frequency": frequency if date_column else None,
            "points": period_points,
            "comparison": period_comparison,
            "seasonality": seasonality,
        },
        "segments": {
            "group_fields": group_columns,
            "top_groups": segments,
        },
    }


def render_descriptive_analysis(
    dataset: pd.DataFrame,
    profile: dict,
    dataset_signature: str,
    sensitive_columns: set[str],
    field_context: dict[str, dict],
    request_narrative,
) -> None:
    st.write(
        "Explore observed metric movements over time and compare selected business "
        "dimensions, then generate a leadership-friendly narrative."
    )
    st.caption(
        "Calculations run locally. Only aggregate summaries, selected group labels, "
        "and optional context are sent for narrative generation. Sensitive fields "
        "marked in Analysis are excluded."
    )
    numeric_columns = [
        str(column)
        for column in dataset.columns
        if str(column) not in sensitive_columns
        and pd.api.types.is_numeric_dtype(dataset[column].dtype)
        and not pd.api.types.is_bool_dtype(dataset[column].dtype)
        and not pd.api.types.is_complex_dtype(dataset[column].dtype)
    ]
    date_columns = descriptive_date_columns(dataset, profile)
    group_columns = descriptive_group_columns(
        dataset,
        sensitive_columns,
        set(date_columns),
    )
    with st.form("descriptive_analysis_controls"):
        measure = st.selectbox(
            "Metric",
            ["Count rows", *numeric_columns],
            help="Sensitive fields are excluded from metric and grouping choices.",
        )
        aggregation = (
            st.selectbox("Aggregation", list(_AGGREGATIONS))
            if measure != "Count rows"
            else "Count rows"
        )
        date_column = st.selectbox("Date field (optional)", [None, *date_columns])
        frequency = st.selectbox(
            "Time period",
            list(_FREQUENCIES),
            index=2,
            disabled=date_column is None,
        )
        groups = st.multiselect(
            "Break down by up to two fields",
            group_columns,
            max_selections=2,
        )
        business_context = st.text_area(
            "Business question or context (optional)",
            key="descriptive_analysis_business_context",
            max_chars=2000,
            placeholder=(
                "For example: We want to understand which products are driving "
                "monthly sales changes."
            ),
            help="Do not include customer names, personal identifiers, or confidential details.",
        )
        submitted = st.form_submit_button(
            "Calculate descriptive summaries",
            type="primary",
        )

    analysis_signature = (
        dataset_signature,
        measure,
        aggregation,
        date_column,
        frequency,
        tuple(groups),
        tuple(sorted(sensitive_columns)),
    )
    narrative_signature = (*analysis_signature, business_context.strip())
    if submitted:
        try:
            summary = build_descriptive_summary(
                dataset,
                metric_column=measure if measure != "Count rows" else None,
                aggregation=aggregation,
                date_column=date_column,
                frequency=frequency,
                group_columns=groups,
                field_context=field_context,
            )
            st.session_state["descriptive_analysis_summary"] = summary
            st.session_state["descriptive_analysis_signature"] = analysis_signature
            st.session_state.pop("descriptive_analysis_report", None)
            st.session_state.pop("descriptive_analysis_report_signature", None)
            st.session_state.pop("descriptive_analysis_error", None)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            st.error(f"Could not calculate descriptive summaries: {error}")
            return

    summary = st.session_state.get("descriptive_analysis_summary")
    if (
        not isinstance(summary, dict)
        or st.session_state.get("descriptive_analysis_signature")
        != analysis_signature
    ):
        st.info("Choose the measure and breakdowns, then calculate the summaries.")
        return

    overview = summary["overview"]
    metric_label = overview["metric"]
    unit = f" {overview['unit']}" if overview.get("unit") else ""
    cards = st.columns(4)
    cards[0].metric("Records used", f"{overview['records_in_summary']:,}")
    cards[1].metric(
        f"{overview['aggregation']} · {metric_label}",
        f"{_format_value(overview['overall_value'])}{unit}",
    )
    if overview["metric"] == "Rows":
        cards[2].metric(
            "Time periods",
            f"{len(summary['time_series']['points']):,}",
        )
        cards[3].metric(
            "Grouping fields",
            f"{len(summary['segments']['group_fields']):,}",
        )
    else:
        cards[2].metric("Average per record", _format_value(overview.get("mean")))
        cards[3].metric(
            "Median per record",
            _format_value(overview.get("median")),
        )
    if overview.get("date_start"):
        st.caption(
            f"Date coverage: {overview['date_start'][:10]} to "
            f"{overview['date_end'][:10]} · {overview['records_in_summary']:,} "
            "records with valid measures and dates."
        )

    time_series = summary["time_series"]
    points = time_series["points"]
    if points:
        st.subheader("Movement over time")
        chart = pd.DataFrame(points).set_index("period")
        st.line_chart(chart["value"])
        comparison = time_series.get("comparison") or {}
        if comparison:
            change = _format_value(comparison["absolute_change"])
            percent = comparison.get("percentage_change")
            percent_text = (
                f" ({_format_value(percent)}%)" if percent is not None else ""
            )
            st.write(
                f"From **{comparison['first_period']}** to **{comparison['last_period']}**, "
                f"the selected measure changed by **{change}{unit}**{percent_text}. "
                "This is a descriptive comparison, not a forecast or causal explanation."
            )

    segment_data = summary["segments"]["top_groups"]
    if segment_data:
        st.subheader("Breakdown by selected dimensions")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        **{
                            f"Dimension · {column}": value
                            for column, value in row["dimensions"].items()
                        },
                        "Aggregate value": row["value"],
                        "Records": row["records"],
                    }
                    for row in segment_data
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    segment_changes = (time_series.get("comparison") or {}).get("segment_changes", [])
    if segment_changes:
        st.subheader("Largest group changes between the latest periods")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        **{
                            f"Dimension · {column}": value
                            for column, value in row["dimensions"].items()
                        },
                        "Previous value": row["previous_value"],
                        "Current value": row["current_value"],
                        "Change": row["absolute_change"],
                    }
                    for row in segment_changes
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    seasonality = time_series.get("seasonality", {})
    for key, title, value_key in (
        ("day_of_week", "Average by day of week", "average_value_per_day"),
        ("month_of_year", "Average by month of year", "average_value_per_month"),
    ):
        seasonal_rows = seasonality.get(key, [])
        if seasonal_rows:
            st.subheader(title)
            st.bar_chart(pd.DataFrame(seasonal_rows).set_index("period")[value_key])
            st.caption(
                "Descriptive averages only; recurring seasonal effects need enough "
                "complete cycles and operational validation."
            )

    if st.button(
        "Generate business narrative",
        type="primary",
        key="generate_descriptive_narrative",
    ):
        try:
            with st.spinner("Writing a narrative from the aggregated summaries..."):
                report = request_narrative(summary, business_context.strip())
            st.session_state["descriptive_analysis_report"] = report
            st.session_state["descriptive_analysis_report_signature"] = narrative_signature
            st.session_state.pop("descriptive_analysis_error", None)
        except requests.Timeout:
            st.session_state["descriptive_analysis_error"] = (
                "Narrative generation timed out. The local descriptive summaries "
                "are still available; try generating the narrative again."
            )
        except requests.RequestException as error:
            st.session_state["descriptive_analysis_error"] = (
                f"Could not generate the business narrative: {error}"
            )
        except (KeyError, TypeError, ValueError) as error:
            st.session_state["descriptive_analysis_error"] = (
                f"Could not read the business narrative: {error}"
            )

    error = st.session_state.get("descriptive_analysis_error")
    if error:
        st.error(error)
    report = st.session_state.get("descriptive_analysis_report")
    if (
        isinstance(report, dict)
        and st.session_state.get("descriptive_analysis_report_signature")
        == narrative_signature
    ):
        st.subheader("Descriptive business narrative")
        st.info(report["executive_summary"])
        for field, title in (
            ("trends", "Trends and metric movements"),
            ("segment_drivers", "Segment contributions and differences"),
            ("seasonality", "Recurring patterns"),
            ("business_implications", "Business interpretation"),
            ("next_questions", "Questions to validate"),
            ("limitations", "Caveats"),
        ):
            items = report[field]
            if not items:
                continue
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {item}")
        st.caption(
            "Narratives describe observed aggregates. Segment differences and "
            "seasonal patterns do not establish causes; review them before acting."
        )
