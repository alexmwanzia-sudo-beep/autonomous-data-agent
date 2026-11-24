"""Dataset-driven suggestions for relevant existing analysis tools."""

import re

import numpy as np
import pandas as pd


TARGET_NAME_PATTERN = re.compile(
    r"(^|[_\s-])(target|outcome|label|class|status|result|gross|sales|revenue|"
    r"amount|price|churn|conversion|demand|stockout|profit|cost)([_\s-]|$)",
    re.IGNORECASE,
)
YEAR_NAME_PATTERN = re.compile(
    r"^(?:year|yr|fiscal[_\s-]?year|calendar[_\s-]?year)$",
    re.IGNORECASE,
)
MONETARY_NAME_PATTERN = re.compile(
    r"(^|[_\s-])(gross|revenue|sales|amount|price|cost|profit|income|"
    r"total|spend|value)([_\s-]|$)",
    re.IGNORECASE,
)
_CURRENCY_TOKEN_PATTERN = re.compile(
    r"[$€£¥₹]|\b(?:USD|EUR|GBP|KES|CAD|AUD)\b",
    re.IGNORECASE,
)
IDENTIFIER_NAME_PATTERN = re.compile(
    r"(^|[_\s-])(id|uuid|identifier|index|record_number)([_\s-]|$)",
    re.IGNORECASE,
)
TIME_NAME_PATTERN = re.compile(
    r"date|time|timestamp|period|month|year|week|day",
    re.IGNORECASE,
)


def parse_analysis_dates(series: pd.Series, column_name: str) -> pd.Series:
    """Parse date-like fields, including numeric columns explicitly named as years."""
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return pd.to_datetime(series, errors="coerce", utc=True)
    if YEAR_NAME_PATTERN.fullmatch(str(column_name).strip()):
        numeric = pd.to_numeric(series, errors="coerce")
        valid_year = (
            numeric.notna()
            & numeric.between(1000, 9999)
            & numeric.mod(1).eq(0)
        )
        year_text = numeric.where(valid_year).astype("Int64").astype("string")
        return pd.to_datetime(year_text, format="%Y", errors="coerce", utc=True)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.Series(
            pd.NaT,
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )
    return pd.to_datetime(series, errors="coerce", format="mixed", utc=True)


def coerce_currency_columns(dataset: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert strongly currency-like text fields to numeric values."""
    result = dataset.copy()
    inferred = []
    for position in range(result.shape[1]):
        series = result.iloc[:, position]
        if not (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ):
            continue
        non_missing = series.dropna().astype(str).str.strip()
        if non_missing.empty:
            continue
        parsed = []
        currency_tokens = 0
        for value in series:
            if pd.isna(value):
                parsed.append(np.nan)
                continue
            text = str(value).strip()
            currency_tokens += bool(_CURRENCY_TOKEN_PATTERN.search(text))
            negative_parentheses = text.startswith("(") and text.endswith(")")
            if negative_parentheses:
                text = text[1:-1]
            text = re.sub(
                r"\b(?:USD|EUR|GBP|KES|CAD|AUD)\b",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = re.sub(r"[\s,$€£¥₹]", "", text)
            if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text):
                parsed.append(np.nan)
                continue
            number = float(text)
            parsed.append(-abs(number) if negative_parentheses else number)

        parse_share = sum(pd.notna(value) for value in parsed) / len(non_missing)
        currency_share = currency_tokens / len(non_missing)
        column_name = str(result.columns[position])
        is_monetary_name = bool(MONETARY_NAME_PATTERN.search(column_name))
        if parse_share < 0.8 or not (is_monetary_name or currency_share >= 0.8):
            continue
        result.isetitem(
            position,
            pd.to_numeric(
                pd.Series(parsed, index=series.index),
                errors="coerce",
            ),
        )
        inferred.append(column_name)
    return result, inferred


def coerce_year_columns(dataset: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Treat well-formed fields named YEAR as calendar dates, not measures."""
    result = dataset.copy()
    inferred = []
    for position in range(result.shape[1]):
        column_name = str(result.columns[position])
        if not YEAR_NAME_PATTERN.fullmatch(column_name.strip()):
            continue
        series = result.iloc[:, position]
        parsed = parse_analysis_dates(series, column_name)
        non_missing = series.notna()
        if (
            non_missing.any()
            and parsed[non_missing].notna().mean() >= 0.8
        ):
            result.isetitem(position, parsed)
            inferred.append(column_name)
    return result, inferred


def data_readiness_score(dataset: pd.DataFrame) -> int:
    """Return a transparent, deterministic data-health score from 0 to 100."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Data readiness requires a pandas DataFrame.")
    if dataset.empty or dataset.shape[1] == 0:
        return 0

    missing_share = float(dataset.isna().to_numpy().mean())
    duplicate_share = float(dataset.duplicated().mean()) if len(dataset) else 0.0
    numeric_columns = [
        position
        for position, dtype in enumerate(dataset.dtypes)
        if pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
        and not pd.api.types.is_complex_dtype(dtype)
    ]
    non_finite_share = 0.0
    if numeric_columns:
        numeric_values = dataset.iloc[:, numeric_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )
        values = numeric_values.to_numpy(dtype=float, na_value=np.nan)
        observed = ~np.isnan(values)
        non_finite_share = (
            float((observed & ~np.isfinite(values)).sum() / observed.sum())
            if observed.any()
            else 0.0
        )
    score = 100 * (
        1
        - 0.6 * missing_share
        - 0.25 * duplicate_share
        - 0.15 * non_finite_share
    )
    return max(0, min(100, round(score)))


def _numeric_columns(dataset: pd.DataFrame) -> list[str]:
    return [
        str(column)
        for column in dataset.columns
        if pd.api.types.is_numeric_dtype(dataset[column].dtype)
        and not pd.api.types.is_bool_dtype(dataset[column].dtype)
        and not pd.api.types.is_complex_dtype(dataset[column].dtype)
    ]


def _categorical_columns(dataset: pd.DataFrame) -> list[str]:
    return [
        str(column)
        for column in dataset.columns
        if (
            pd.api.types.is_object_dtype(dataset[column].dtype)
            or pd.api.types.is_string_dtype(dataset[column].dtype)
            or pd.api.types.is_bool_dtype(dataset[column].dtype)
            or isinstance(dataset[column].dtype, pd.CategoricalDtype)
        )
    ]


def _date_columns(dataset: pd.DataFrame) -> list[dict]:
    candidates = []
    for column in dataset.columns:
        series = dataset[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not YEAR_NAME_PATTERN.fullmatch(str(column).strip())
        ):
            continue
        parsed = parse_analysis_dates(series, str(column))
        non_missing = series.notna()
        if (
            non_missing.any()
            and parsed[non_missing].notna().mean() < 0.8
        ):
            continue

        valid = parsed.dropna()
        if len(valid) < 8 or valid.nunique() < 4:
            continue
        candidates.append(
            {
                "column": str(column),
                "valid_dates": int(len(valid)),
                "distinct_dates": int(valid.nunique()),
                "start": str(valid.min()),
                "end": str(valid.max()),
            }
        )
    return candidates


def build_analysis_recommendations(dataset: pd.DataFrame) -> dict:
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Dataset-specific recommendations require a pandas DataFrame.")
    if dataset.empty or dataset.shape[1] == 0:
        return {
            "summary": "The dataset has no rows or fields to analyze.",
            "signals": [],
            "recommendations": [],
        }

    row_count, column_count = dataset.shape
    numeric = _numeric_columns(dataset)
    categorical = _categorical_columns(dataset)
    date_fields = _date_columns(dataset)
    numeric_candidates = [
        column
        for column in numeric
        if not IDENTIFIER_NAME_PATTERN.search(column)
        and dataset[column].nunique(dropna=True) > 1
    ]
    target_candidates = []
    for column in dataset.columns:
        name = str(column)
        series = dataset[column]
        cardinality = int(series.nunique(dropna=True))
        if IDENTIFIER_NAME_PATTERN.search(name):
            continue
        if not TARGET_NAME_PATTERN.search(name):
            continue
        if cardinality < 2:
            continue
        is_numeric = (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
            and not pd.api.types.is_complex_dtype(series.dtype)
        )
        if not is_numeric and cardinality > 50:
            continue
        target_candidates.append(
            {
                "column": name,
                "type": "numeric" if is_numeric else "categorical",
                "distinct_values": cardinality,
                "non_missing": int(series.notna().sum()),
            }
        )

    missing_percent = dataset.isna().mean().mul(100)
    missing_fields = [
        {
            "column": str(column),
            "missing_percent": round(float(percent), 2),
            "missing_count": int(dataset[column].isna().sum()),
        }
        for column, percent in missing_percent.items()
        if percent > 0
    ]
    missing_fields.sort(key=lambda item: (-item["missing_percent"], item["column"]))
    exact_duplicates = int(dataset.duplicated().sum())
    identifier_candidates = [
        str(column)
        for column in dataset.columns
        if IDENTIFIER_NAME_PATTERN.search(str(column))
        or (
            dataset[column].nunique(dropna=True) >= max(20, int(row_count * 0.9))
            and dataset[column].nunique(dropna=True) > 1
        )
    ]
    segments = [
        {
            "column": column,
            "groups": int(dataset[column].nunique(dropna=True)),
        }
        for column in categorical
        if 2 <= dataset[column].nunique(dropna=True) <= 20
    ]

    recommendations = []
    if missing_fields or exact_duplicates:
        evidence = []
        if missing_fields:
            evidence.append(
                "missingness in "
                + ", ".join(
                    f"{item['column']} ({item['missing_percent']:.1f}%)"
                    for item in missing_fields[:3]
                )
            )
        if exact_duplicates:
            evidence.append(f"{exact_duplicates:,} exact duplicate row(s)")
        recommendations.append(
            {
                "priority": "Review first",
                "title": "Check data quality signals",
                "evidence": "; ".join(evidence),
                "why": (
                    "Missingness or repeated records can affect downstream "
                    "comparisons. Verify whether they are errors or meaningful."
                ),
                "section": "analysis-quality",
            }
        )

    if date_fields:
        date_summary = ", ".join(
            f"{item['column']} ({item['start'][:10]} to {item['end'][:10]})"
            for item in date_fields[:3]
        )
        recommendations.append(
            {
                "priority": "Good fit",
                "title": "Explore change over time",
                "evidence": f"Date-like fields: {date_summary}",
                "why": (
                    "The dataset has varying timestamps, so trend, seasonality, "
                    "and early-versus-late changes may be measurable."
                ),
                "section": "analysis-time-target",
            }
        )

    if target_candidates and len(dataset.columns) > 1:
        candidates_text = ", ".join(
            f"{item['column']} ({item['type']}, {item['distinct_values']} values)"
            for item in target_candidates[:5]
        )
        recommendations.append(
            {
                "priority": "Candidate",
                "title": "Screen fields against a possible outcome",
                "evidence": f"Outcome-like column names: {candidates_text}",
                "why": (
                    "The names suggest possible outcomes, but confirm with domain "
                    "knowledge before choosing one. Association does not prove cause."
                ),
                "section": "analysis-statistics",
            }
        )
    elif len(numeric_candidates) >= 2 or (
        numeric_candidates and any(column in categorical for column in dataset.columns)
    ):
        recommendations.append(
            {
                "priority": "Choose a goal",
                "title": "Compare fields with a user-selected outcome",
                "evidence": (
                    f"{len(numeric_candidates)} varying numeric field(s) and "
                    f"{len(categorical)} categorical field(s) are available."
                ),
                "why": (
                    "Choose an outcome that matters to your question; statistical "
                    "screening can then compare it with supported fields."
                ),
                "section": "analysis-statistics",
            }
        )

    if segments and numeric_candidates:
        segment_summary = ", ".join(
            f"{item['column']} ({item['groups']} groups)"
            for item in segments[:4]
        )
        recommendations.append(
            {
                "priority": "Good fit",
                "title": "Compare groups and their coverage",
                "evidence": (
                    f"Segment fields: {segment_summary}; varying numeric measures: "
                    f"{len(numeric_candidates)}."
                ),
                "why": (
                    "Group comparisons can reveal coverage gaps or distribution "
                    "shifts. Differences may reflect collection practices, not causes."
                ),
                "section": "analysis-cohorts",
            }
        )

    if row_count >= 20 and len(numeric_candidates) >= 2:
        recommendations.append(
            {
                "priority": "Optional",
                "title": "Look for unusual combinations of measurements",
                "evidence": (
                    f"{row_count:,} rows and {len(numeric_candidates)} varying "
                    "non-identifier numeric fields."
                ),
                "why": (
                    "A multivariate screen can flag records that differ jointly "
                    "from the rest; investigate flags rather than treating them as errors."
                ),
                "section": "analysis-anomalies",
            }
        )

    if identifier_candidates:
        recommendations.append(
            {
                "priority": "Modeling caution",
                "title": "Review identifier-like fields before modeling",
                "evidence": "Possible identifiers: " + ", ".join(identifier_candidates[:8]),
                "why": (
                    "Identifiers often encode row identity rather than reusable "
                    "signal and can create leakage or misleading associations."
                ),
                "section": "analysis-readiness",
            }
        )

    if row_count < 20:
        recommendations.append(
            {
                "priority": "Data limitation",
                "title": "Treat inferential findings cautiously",
                "evidence": f"Only {row_count:,} row(s) are available.",
                "why": (
                    "Some tests and group comparisons need more observations; "
                    "prioritize descriptive checks and note uncertainty."
                ),
                "section": "analysis-statistics",
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "Explore",
                "title": "Start with a question and a candidate outcome",
                "evidence": (
                    f"{row_count:,} rows and {column_count:,} fields were inspected; "
                    "no strong automated analysis cue was detected."
                ),
                "why": (
                    "Automated heuristics cannot infer the business decision. "
                    "Use the relationship explorer or ask the analysis assistant."
                ),
                "section": "analysis-relationships",
            }
        )

    return {
        "summary": (
            f"Detected {len(date_fields)} date-like field(s), "
            f"{len(target_candidates)} possible outcome field(s), "
            f"{len(segments)} group field(s), and "
            f"{len(numeric_candidates)} varying numeric measure(s)."
        ),
        "signals": {
            "rows": row_count,
            "columns": column_count,
            "date_fields": date_fields,
            "candidate_outcomes": target_candidates,
            "segment_fields": segments,
            "numeric_measure_fields": numeric_candidates,
            "missing_fields": missing_fields,
            "exact_duplicate_rows": exact_duplicates,
            "identifier_candidates": identifier_candidates,
        },
        "recommendations": recommendations,
    }
