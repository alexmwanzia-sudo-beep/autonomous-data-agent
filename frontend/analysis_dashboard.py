import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def _parsed_dates(series: pd.Series) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return None

    present = series.notna()
    if not present.any():
        return None
    text = series.astype("string")
    date_shaped = text.str.contains(
        r"[-/:]|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b",
        case=False,
        regex=True,
        na=False,
    )
    if date_shaped[present].mean() < 0.8:
        return None
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if parsed.notna().sum() / int(present.sum()) < 0.8:
        return None
    return parsed


def apply_dashboard_filters(
    dataset: pd.DataFrame,
    search: str = "",
    filters: dict | None = None,
    conditions: list[dict] | None = None,
    match_all: bool = True,
) -> pd.DataFrame:
    """Return rows matching search, simple filters, and query-builder conditions."""
    mask = pd.Series(True, index=dataset.index)
    if search.strip():
        search_mask = pd.Series(False, index=dataset.index)
        for column in dataset.columns:
            search_mask |= dataset[column].astype("string").str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False,
            )
        mask &= search_mask

    condition_masks = []
    for condition in conditions or []:
        column = condition.get("column")
        if column not in dataset.columns:
            continue
        series = dataset[column]
        operator = condition.get("operator")
        value = condition.get("value")

        if pd.api.types.is_numeric_dtype(series):
            typed = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf],
                np.nan,
            )
            if operator == "Is empty":
                condition_mask = typed.isna()
            elif operator == "Is not empty":
                condition_mask = typed.notna()
            elif operator == "Equals":
                condition_mask = typed.eq(value)
            elif operator == "Does not equal":
                condition_mask = typed.ne(value) & typed.notna()
            elif operator == "Greater than":
                condition_mask = typed.gt(value)
            elif operator == "At least":
                condition_mask = typed.ge(value)
            elif operator == "Less than":
                condition_mask = typed.lt(value)
            elif operator == "At most":
                condition_mask = typed.le(value)
            elif operator == "Between":
                condition_mask = typed.between(value[0], value[1], inclusive="both")
            else:
                continue
        else:
            parsed_dates = _parsed_dates(series)
            if parsed_dates is not None:
                typed_dates = pd.to_datetime(series, errors="coerce", utc=True).dt.date
                if operator == "Is empty":
                    condition_mask = typed_dates.isna()
                elif operator == "Is not empty":
                    condition_mask = typed_dates.notna()
                elif operator == "On":
                    condition_mask = typed_dates.eq(value)
                elif operator == "Before":
                    condition_mask = typed_dates.lt(value)
                elif operator == "After":
                    condition_mask = typed_dates.gt(value)
                elif operator == "Between":
                    condition_mask = typed_dates.ge(value[0]) & typed_dates.le(value[1])
                else:
                    continue
            else:
                typed = series.astype("string")
                normalized = typed.str.casefold()
                if operator == "Is empty":
                    condition_mask = series.isna() | typed.str.strip().eq("")
                elif operator == "Is not empty":
                    condition_mask = series.notna() & typed.str.strip().ne("")
                elif operator == "Equals":
                    condition_mask = normalized.eq(str(value).casefold())
                elif operator == "Does not equal":
                    condition_mask = normalized.ne(str(value).casefold()) & typed.notna()
                elif operator == "Contains":
                    condition_mask = typed.str.contains(
                        value,
                        case=False,
                        regex=False,
                        na=False,
                    )
                elif operator == "Does not contain":
                    condition_mask = ~typed.str.contains(
                        value,
                        case=False,
                        regex=False,
                        na=False,
                    ) & typed.notna()
                elif operator == "Starts with":
                    condition_mask = typed.str.casefold().str.startswith(
                        str(value).casefold(),
                        na=False,
                    )
                elif operator == "Ends with":
                    condition_mask = typed.str.casefold().str.endswith(
                        str(value).casefold(),
                        na=False,
                    )
                elif operator == "Is any of":
                    condition_mask = normalized.isin(
                        [str(item).casefold() for item in value]
                    )
                else:
                    continue
        condition_masks.append(condition_mask.fillna(False))

    if condition_masks:
        query_mask = condition_masks[0].copy()
        for condition_mask in condition_masks[1:]:
            if match_all:
                query_mask &= condition_mask
            else:
                query_mask |= condition_mask
        mask &= query_mask

    for column, condition in (filters or {}).items():
        if column not in dataset.columns:
            continue
        series = dataset[column]
        kind = condition.get("kind")
        value = condition.get("value")
        if kind == "range":
            numeric = pd.to_numeric(series, errors="coerce")
            mask &= numeric.between(value[0], value[1], inclusive="both").fillna(False)
        elif kind == "values":
            values = series.astype("string")
            selected = values.isin(value.get("selected", []))
            if value.get("include_missing", False):
                selected |= series.isna()
            mask &= selected
        elif kind == "contains":
            mask &= series.astype("string").str.contains(
                value,
                case=False,
                regex=False,
                na=False,
            )
        elif kind == "date_range":
            parsed = pd.to_datetime(series, errors="coerce", utc=True)
            dates = parsed.dt.date
            mask &= dates.ge(value[0]) & dates.le(value[1])

    return dataset.loc[mask].copy()


def _render_condition_value(
    series: pd.Series,
    operator: str,
    key: str,
) -> object:
    if operator in {"Is empty", "Is not empty"}:
        return None

    if pd.api.types.is_numeric_dtype(series):
        if operator == "Between":
            left, right = st.columns(2)
            with left:
                lower = st.number_input("Minimum", value=0.0, key=f"{key}_low")
            with right:
                upper = st.number_input("Maximum", value=0.0, key=f"{key}_high")
            return (lower, upper)
        return st.number_input("Value", value=0.0, key=f"{key}_value")

    parsed_dates = _parsed_dates(series)
    if parsed_dates is not None and parsed_dates.notna().any():
        dates = parsed_dates.dropna().dt.date
        first_date, last_date = dates.min(), dates.max()
        if operator == "Between":
            selection = st.date_input(
                "Date range",
                value=(first_date, last_date),
                min_value=first_date,
                max_value=last_date,
                key=f"{key}_range",
            )
            if isinstance(selection, tuple) and len(selection) == 2:
                return selection
            return (first_date, last_date)
        return st.date_input(
            "Date",
            value=first_date,
            min_value=first_date,
            max_value=last_date,
            key=f"{key}_date",
        )

    if operator == "Is any of":
        values = series.dropna().astype("string").unique().tolist()
        if len(values) > 100:
            st.caption(
                "Showing the first 100 distinct values. Use multiple conditions "
                "for values outside this list."
            )
            values = values[:100]
        return st.multiselect(
            "Values",
            options=values,
            key=f"{key}_values",
        )
    return st.text_input("Value", key=f"{key}_value")


def _render_filters(
    dataset: pd.DataFrame,
    key_suffix: str,
) -> tuple[str, list[dict], bool]:
    search = st.text_input(
        "Search across all columns",
        placeholder="Search values in the dataset",
        key=f"dashboard_search_{key_suffix}",
    )
    condition_key = f"dashboard_query_conditions_{key_suffix}"
    if condition_key not in st.session_state:
        st.session_state[condition_key] = []
    condition_ids = st.session_state[condition_key]

    all_conditions, any_condition = st.columns([1, 1])
    with all_conditions:
        match_type = st.selectbox(
            "Combine conditions",
            ("Match all (AND)", "Match any (OR)"),
            key=f"dashboard_query_match_{key_suffix}",
            help="All conditions must match, or at least one must match.",
        )
    with any_condition:
        if st.button("Add condition", key=f"dashboard_add_condition_{key_suffix}"):
            next_id = max(condition_ids, default=-1) + 1
            condition_ids.append(next_id)
            st.session_state[condition_key] = condition_ids

    conditions = []
    field_options = ["Select a field"] + [str(column) for column in dataset.columns]
    for condition_id in list(condition_ids):
        field_col, operator_col, value_col, remove_col = st.columns([1.1, 1.15, 1.7, 0.55])
        widget_prefix = f"dashboard_condition_{key_suffix}_{condition_id}"
        with field_col:
            column = st.selectbox(
                "Field",
                field_options,
                key=f"{widget_prefix}_field",
            )
        if column == "Select a field":
            operators = ("Is empty", "Is not empty")
            series = None
        else:
            series = dataset[column]
            if pd.api.types.is_numeric_dtype(series):
                operators = (
                    "Equals",
                    "Does not equal",
                    "Greater than",
                    "At least",
                    "Less than",
                    "At most",
                    "Between",
                    "Is empty",
                    "Is not empty",
                )
            elif _parsed_dates(series) is not None:
                operators = (
                    "On",
                    "Before",
                    "After",
                    "Between",
                    "Is empty",
                    "Is not empty",
                )
            else:
                operators = (
                    "Equals",
                    "Does not equal",
                    "Contains",
                    "Does not contain",
                    "Starts with",
                    "Ends with",
                    "Is any of",
                    "Is empty",
                    "Is not empty",
                )
        with operator_col:
            operator = st.selectbox(
                "Operator",
                operators,
                key=f"{widget_prefix}_operator",
                disabled=series is None,
            )
        with value_col:
            value = (
                _render_condition_value(series, operator, widget_prefix)
                if series is not None
                else None
            )
        with remove_col:
            if st.button("Remove", key=f"{widget_prefix}_remove"):
                condition_ids.remove(condition_id)
                st.session_state[condition_key] = condition_ids
                st.rerun()
        if series is not None:
            conditions.append(
                {"column": column, "operator": operator, "value": value}
            )

    if not condition_ids:
        st.caption("Add conditions to filter by values, ranges, dates, or missingness.")
    return search, conditions, match_type == "Match all (AND)"


def _is_identifier_or_sensitive(column: object) -> bool:
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(column))
    tokens = set(re.split(r"[^a-z0-9]+", name.casefold()))
    return bool(
        tokens
        & {
            "id",
            "uuid",
            "identifier",
            "email",
            "phone",
            "mobile",
            "address",
            "ssn",
            "postal",
            "zip",
        }
    )


def build_automatic_insights(dataset: pd.DataFrame) -> dict:
    """Build local, descriptive dashboard queries without requiring user syntax."""
    field_rows = []
    numeric_values = {}
    category_columns = []
    for column in dataset.columns:
        series = dataset[column]
        missing_count = int(series.isna().sum())
        parsed_dates = _parsed_dates(series)
        if pd.api.types.is_numeric_dtype(series):
            field_type = "Numeric"
            if not _is_identifier_or_sensitive(column):
                numeric_values[column] = pd.to_numeric(
                    series,
                    errors="coerce",
                ).replace([np.inf, -np.inf], np.nan)
        elif parsed_dates is not None:
            field_type = "Date/time"
        elif pd.api.types.is_bool_dtype(series):
            field_type = "Boolean"
            if not _is_identifier_or_sensitive(column):
                category_columns.append(column)
        else:
            field_type = "Category/text"
            if (
                not _is_identifier_or_sensitive(column)
                and 2 <= series.nunique(dropna=True) <= 50
            ):
                category_columns.append(column)

        field_rows.append(
            {
                "Field": str(column),
                "Type": field_type,
                "Missing rows": missing_count,
                "Missing (%)": missing_count / max(len(dataset), 1) * 100,
                "Distinct values": int(series.nunique(dropna=True)),
            }
        )

    numeric_rows = []
    for column, series in numeric_values.items():
        valid = series.dropna()
        if valid.empty:
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        spread = q3 - q1
        outlier_count = (
            int(((valid < q1 - 1.5 * spread) | (valid > q3 + 1.5 * spread)).sum())
            if spread > 0
            else 0
        )
        numeric_rows.append(
            {
                "Field": str(column),
                "Valid rows": int(valid.size),
                "Mean": float(valid.mean()),
                "Median": float(valid.median()),
                "Std. dev.": float(valid.std()) if valid.size > 1 else 0.0,
                "Minimum": float(valid.min()),
                "Maximum": float(valid.max()),
                "IQR outliers": outlier_count,
            }
        )

    correlation_pairs = []
    eligible_numeric = {
        column: values
        for column, values in numeric_values.items()
        if values.nunique(dropna=True) > 1
    }
    if len(eligible_numeric) > 1:
        numeric_frame = pd.DataFrame(
            {column: values.to_numpy() for column, values in eligible_numeric.items()}
        )
        columns = list(numeric_frame.columns)[:30]
        numeric_frame = numeric_frame[columns]
        correlations = numeric_frame.corr()
        for left_index, left in enumerate(columns):
            for right in columns[left_index + 1 :]:
                paired = numeric_frame[[left, right]].dropna()
                if len(paired) < 3:
                    continue
                correlation = correlations.loc[left, right]
                if pd.notna(correlation):
                    correlation_pairs.append(
                        {
                            "Fields": f"{left} ↔ {right}",
                            "Correlation": float(correlation),
                            "Paired rows": int(len(paired)),
                        }
                    )
        correlation_pairs.sort(
            key=lambda row: abs(row["Correlation"]),
            reverse=True,
        )

    return {
        "fields": pd.DataFrame(field_rows),
        "numeric": pd.DataFrame(numeric_rows),
        "correlations": pd.DataFrame(correlation_pairs[:10]),
        "numeric_columns": [
            column
            for column, series in numeric_values.items()
            if series.notna().any()
        ],
        "category_columns": category_columns,
    }


def _render_automatic_time_trend(
    dataset: pd.DataFrame,
    numeric_columns: list[str],
    key_suffix: str,
) -> None:
    date_columns = [
        column
        for column in dataset.columns
        if _parsed_dates(dataset[column]) is not None
    ]
    if not date_columns:
        return

    st.markdown("**Possible time pattern**")
    date_column = st.selectbox(
        "Date or time field",
        date_columns,
        key=f"dashboard_auto_date_{key_suffix}",
    )
    measure_options = ["Record count"] + numeric_columns
    measure = st.selectbox(
        "Measure over time",
        measure_options,
        key=f"dashboard_auto_time_measure_{key_suffix}",
    )

    parsed = _parsed_dates(dataset[date_column])
    if parsed is None:
        return
    dates = pd.to_datetime(parsed, errors="coerce", utc=True).dt.tz_convert(None)
    if measure == "Record count":
        values = pd.Series(1.0, index=dataset.index)
        aggregation = "Record count"
    else:
        values = pd.to_numeric(dataset[measure], errors="coerce").replace(
            [np.inf, -np.inf],
            np.nan,
        )
        aggregation = f"Mean {measure}"

    trend = pd.DataFrame(
        {"Date": dates.to_numpy(), "Value": values.to_numpy()}
    ).dropna()
    if len(trend) < 2:
        st.info("There are not enough valid dates and values to show a time pattern.")
        return

    span_days = int((trend["Date"].max() - trend["Date"].min()).days)
    if span_days > 365:
        trend["Period"] = trend["Date"].dt.to_period("M").dt.to_timestamp()
        period_label = "month"
    elif span_days > 45:
        trend["Period"] = trend["Date"].dt.to_period("W").dt.start_time
        period_label = "week"
    else:
        trend["Period"] = trend["Date"].dt.floor("D")
        period_label = "day"

    if measure == "Record count":
        summary = trend.groupby("Period").size().rename("Value").reset_index()
    else:
        summary = trend.groupby("Period")["Value"].mean().reset_index()
    if len(summary) < 2:
        st.info("The selected time field has fewer than two distinct periods.")
        return

    figure = px.line(
        summary,
        x="Period",
        y="Value",
        markers=True,
        title=f"{aggregation} by {period_label}",
        template="plotly_dark",
    )
    st.plotly_chart(
        figure,
        use_container_width=True,
        key=f"dashboard_auto_time_chart_{key_suffix}",
    )
    st.caption(
        f"Automatically grouped by {period_label}; use the Analysis time-series "
        "view for more detailed seasonal and trend testing."
    )


def _render_automatic_exploration(dataset: pd.DataFrame, key_suffix: str) -> None:
    st.subheader("Automatic exploration")
    st.caption(
        "The dashboard automatically checks completeness, numeric patterns, "
        "relationships, and useful category breakdowns. No query syntax needed."
    )
    insights = build_automatic_insights(dataset)
    fields = insights["fields"]
    missing = fields[fields["Missing rows"] > 0].sort_values(
        "Missing (%)",
        ascending=False,
    )

    quality_column, relationship_column = st.columns(2)
    with quality_column:
        st.markdown("**Completeness by field**")
        if missing.empty:
            st.success("No missing values in the current result.")
        else:
            missing_chart = px.bar(
                missing.head(15).sort_values("Missing (%)"),
                x="Missing (%)",
                y="Field",
                orientation="h",
                title="Fields with the most missing data",
                template="plotly_dark",
            )
            st.plotly_chart(
                missing_chart,
                use_container_width=True,
                key=f"dashboard_auto_missing_{key_suffix}",
            )
    with relationship_column:
        st.markdown("**Strongest numeric relationships**")
        correlations = insights["correlations"]
        if correlations.empty:
            st.info("At least two varying numeric fields with paired values are needed.")
        else:
            relationship_chart = px.bar(
                correlations.head(8).sort_values("Correlation"),
                x="Correlation",
                y="Fields",
                orientation="h",
                color="Correlation",
                color_continuous_scale="RdBu",
                range_color=(-1, 1),
                title="Highest absolute correlations",
                template="plotly_dark",
            )
            st.plotly_chart(
                relationship_chart,
                use_container_width=True,
                key=f"dashboard_auto_correlations_{key_suffix}",
            )
            st.caption(
                "Correlation shows association, not causation. Pair counts are "
                "available in the field summary below."
            )

    with st.expander("Numeric summaries and data-quality details", expanded=False):
        if insights["numeric"].empty:
            st.info("No numeric fields are available for descriptive summaries.")
        else:
            st.dataframe(
                insights["numeric"],
                hide_index=True,
                use_container_width=True,
            )
        if not correlations.empty:
            st.dataframe(
                correlations,
                hide_index=True,
                use_container_width=True,
            )
        st.dataframe(fields, hide_index=True, use_container_width=True)
        st.caption(
            "IQR outliers are observations beyond 1.5× the interquartile range; "
            "they are review flags, not automatic errors."
        )

    numeric_columns = insights["numeric_columns"]
    if numeric_columns:
        st.markdown("**Numeric distributions**")
        chosen_numeric = st.selectbox(
            "Choose a numeric field",
            numeric_columns,
            key=f"dashboard_auto_numeric_{key_suffix}",
        )
        values = pd.to_numeric(dataset[chosen_numeric], errors="coerce").replace(
            [np.inf, -np.inf],
            np.nan,
        )
        distribution = px.histogram(
            x=values.dropna(),
            nbins=40,
            labels={"x": chosen_numeric},
            title=f"Distribution of {chosen_numeric}",
            template="plotly_dark",
        )
        st.plotly_chart(
            distribution,
            use_container_width=True,
            key=f"dashboard_auto_distribution_{key_suffix}",
        )

    category_columns = insights["category_columns"]
    if category_columns:
        st.markdown("**Most informative category breakdown**")
        category_scores = {
            column: dataset[column]
            .value_counts(normalize=True, dropna=False)
            .pipe(lambda shares: float(-(shares * np.log2(shares)).sum()))
            for column in category_columns
        }
        default_category = max(category_columns, key=category_scores.get)
        chosen_category = st.selectbox(
            "Choose a category field",
            category_columns,
            index=category_columns.index(default_category),
            key=f"dashboard_auto_category_{key_suffix}",
        )
        counts = (
            dataset[chosen_category]
            .fillna("(Missing)")
            .astype("string")
            .value_counts()
            .head(20)
            .rename_axis(chosen_category)
            .reset_index(name="Rows")
        )
        category_chart = px.bar(
            counts,
            x=chosen_category,
            y="Rows",
            title=f"Most common values in {chosen_category}",
            template="plotly_dark",
        )
        st.plotly_chart(
            category_chart,
            use_container_width=True,
            key=f"dashboard_auto_category_chart_{key_suffix}",
        )

    _render_automatic_time_trend(dataset, numeric_columns, key_suffix)


def _render_chart(dataset: pd.DataFrame, key_suffix: str) -> None:
    numeric_columns = [
        column
        for column in dataset.columns
        if pd.api.types.is_numeric_dtype(dataset[column])
    ]
    date_columns = {
        column: dates
        for column in dataset.columns
        if (dates := _parsed_dates(dataset[column])) is not None
    }
    category_columns = [
        column
        for column in dataset.columns
        if column not in numeric_columns and column not in date_columns
    ]
    chart_type = st.selectbox(
        "Visualization",
        (
            "Distribution",
            "Bar / aggregate",
            "Scatter",
            "Line",
            "Box plot",
            "Correlation heatmap",
        ),
        key=f"dashboard_chart_type_{key_suffix}",
    )
    figure = None

    if chart_type == "Distribution":
        columns = numeric_columns + category_columns
        if not columns:
            st.info("No columns are available to visualize.")
            return
        column = st.selectbox(
            "Column",
            columns,
            key=f"dashboard_distribution_column_{key_suffix}",
        )
        if column in numeric_columns:
            values = pd.to_numeric(dataset[column], errors="coerce").replace(
                [np.inf, -np.inf],
                np.nan,
            )
            figure = px.histogram(
                x=values.dropna(),
                nbins=40,
                labels={"x": column},
                title=f"Distribution of {column}",
                template="plotly_dark",
            )
        else:
            counts = (
                dataset[column]
                .fillna("(Missing)")
                .astype("string")
                .value_counts()
                .head(30)
                .rename_axis(column)
                .reset_index(name="Rows")
            )
            figure = px.bar(
                counts,
                x=column,
                y="Rows",
                title=f"Top values in {column}",
                template="plotly_dark",
            )
    elif chart_type == "Bar / aggregate":
        if not category_columns:
            st.info("No categorical columns are available for a grouped bar chart.")
            return
        left, middle, right = st.columns(3)
        with left:
            dimension = st.selectbox(
                "Group by",
                category_columns,
                key=f"dashboard_bar_dimension_{key_suffix}",
            )
        with middle:
            measure = st.selectbox(
                "Measure",
                ["Row count"] + numeric_columns,
                key=f"dashboard_bar_measure_{key_suffix}",
            )
        with right:
            aggregation = st.selectbox(
                "Aggregation",
                ("Mean", "Sum", "Median"),
                key=f"dashboard_bar_aggregation_{key_suffix}",
                disabled=measure == "Row count",
            )
        if measure == "Row count":
            summary = (
                dataset[dimension]
                .fillna("(Missing)")
                .astype("string")
                .value_counts()
                .head(30)
                .rename_axis(dimension)
                .reset_index(name="Rows")
            )
            value_column = "Rows"
        else:
            working = dataset[[dimension, measure]].copy()
            working[measure] = pd.to_numeric(
                working[measure],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan)
            grouped = working.groupby(dimension, dropna=False)[measure]
            summary = getattr(grouped, aggregation.lower())().reset_index()
            summary = summary.sort_values(measure, ascending=False).head(30)
            summary[dimension] = summary[dimension].fillna("(Missing)").astype("string")
            value_column = measure
        figure = px.bar(
            summary,
            x=dimension,
            y=value_column,
            title=f"{value_column} by {dimension}",
            template="plotly_dark",
        )
    elif chart_type == "Scatter":
        if len(numeric_columns) < 2:
            st.info("At least two numeric columns are needed for a scatter plot.")
            return
        left, middle, right = st.columns(3)
        with left:
            x_column = st.selectbox(
                "X axis",
                numeric_columns,
                key=f"dashboard_scatter_x_{key_suffix}",
            )
        remaining = [column for column in numeric_columns if column != x_column]
        with middle:
            y_column = st.selectbox(
                "Y axis",
                remaining,
                key=f"dashboard_scatter_y_{key_suffix}",
            )
        with right:
            color_options = ["None"] + category_columns
            color_column = st.selectbox(
                "Color by",
                color_options,
                key=f"dashboard_scatter_color_{key_suffix}",
            )
        figure = px.scatter(
            dataset,
            x=x_column,
            y=y_column,
            color=None if color_column == "None" else color_column,
            title=f"{y_column} by {x_column}",
            template="plotly_dark",
        )
    elif chart_type == "Line":
        x_options = list(date_columns) + [
            column for column in numeric_columns if column not in date_columns
        ]
        if not x_options or not numeric_columns:
            st.info("A line chart needs a date or numeric X column and a numeric measure.")
            return
        left, right = st.columns(2)
        with left:
            x_column = st.selectbox(
                "X axis",
                x_options,
                key=f"dashboard_line_x_{key_suffix}",
            )
        y_options = [column for column in numeric_columns if column != x_column]
        if not y_options:
            st.info("Choose a different numeric column for the line chart measure.")
            return
        with right:
            y_column = st.selectbox(
                "Measure",
                y_options,
                key=f"dashboard_line_y_{key_suffix}",
            )
        line_data = dataset[[x_column, y_column]].copy()
        if x_column in date_columns:
            line_data[x_column] = date_columns[x_column]
        line_data = line_data.sort_values(x_column)
        figure = px.line(
            line_data,
            x=x_column,
            y=y_column,
            title=f"{y_column} over {x_column}",
            template="plotly_dark",
        )
    elif chart_type == "Box plot":
        if not numeric_columns:
            st.info("No numeric columns are available for a box plot.")
            return
        left, right = st.columns(2)
        with left:
            y_column = st.selectbox(
                "Numeric column",
                numeric_columns,
                key=f"dashboard_box_y_{key_suffix}",
            )
        with right:
            x_options = ["None"] + category_columns
            x_column = st.selectbox(
                "Group by (optional)",
                x_options,
                key=f"dashboard_box_x_{key_suffix}",
            )
        figure = px.box(
            dataset,
            x=None if x_column == "None" else x_column,
            y=y_column,
            title=f"Distribution of {y_column}",
            template="plotly_dark",
        )
    else:
        if len(numeric_columns) < 2:
            st.info("At least two numeric columns are needed for a correlation heatmap.")
            return
        selected_numeric = st.multiselect(
            "Numeric columns",
            numeric_columns,
            default=numeric_columns[: min(12, len(numeric_columns))],
            key=f"dashboard_heatmap_columns_{key_suffix}",
        )
        if len(selected_numeric) < 2:
            st.info("Select at least two columns for the correlation heatmap.")
            return
        correlation = (
            dataset[selected_numeric]
            .replace([np.inf, -np.inf], np.nan)
            .corr()
        )
        figure = px.imshow(
            correlation,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            title="Numeric correlation",
            template="plotly_dark",
        )

    if figure is not None:
        figure.update_layout(hovermode="closest")
        st.plotly_chart(
            figure,
            use_container_width=True,
            key=f"dashboard_chart_{key_suffix}",
        )


def render_dashboard(dataset: pd.DataFrame, dataset_signature: str = "current") -> None:
    """Render a filterable, chartable view of the current uploaded dataset."""
    if dataset.empty or not len(dataset.columns):
        st.info("The current dataset has no rows or columns to display.")
        return

    key_suffix = "".join(
        character for character in str(dataset_signature) if character.isalnum()
    )[:24] or "current"
    with st.expander("Optional: filter records", expanded=False):
        search, conditions, match_all = _render_filters(dataset, key_suffix)

    filtered = apply_dashboard_filters(
        dataset,
        search,
        conditions=conditions,
        match_all=match_all,
    )
    missing_share = (
        float(filtered.isna().to_numpy().sum()) / max(filtered.size, 1) * 100
    )
    metrics = st.columns(4)
    metrics[0].metric("Rows in result", f"{len(filtered):,}")
    metrics[1].metric("Columns", f"{len(filtered.columns):,}")
    metrics[2].metric("Missing cells", f"{missing_share:.1f}%")
    metrics[3].metric("Exact duplicate rows", f"{int(filtered.duplicated().sum()):,}")
    st.caption(f"Showing {len(filtered):,} of {len(dataset):,} source rows.")

    if filtered.empty:
        st.info("No rows match the optional filters. Adjust or clear them to continue.")
    else:
        _render_automatic_exploration(filtered, key_suffix)
        with st.expander("Optional: customize another visualization", expanded=False):
            _render_chart(filtered, key_suffix)

    st.subheader("Filtered data")
    display_columns = st.multiselect(
        "Columns to display",
        options=list(filtered.columns),
        default=list(filtered.columns),
        key=f"dashboard_display_columns_{key_suffix}",
    )
    if display_columns:
        st.dataframe(
            filtered[display_columns].head(5000),
            hide_index=True,
            use_container_width=True,
        )
        if len(filtered) > 5000:
            st.caption("Showing the first 5,000 matching rows; download for the full result.")
        st.download_button(
            "Download filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_analysis.csv",
            mime="text/csv",
            key=f"dashboard_download_{key_suffix}",
        )
    else:
        st.info("Select at least one column to show the table.")
