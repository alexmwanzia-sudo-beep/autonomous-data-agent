"""Conservative semantic hints for columns whose stored types hide their meaning."""

import re
from collections.abc import Iterable

import pandas as pd


_IDENTIFIER_NAME = re.compile(
    r"^(?:id|uuid|identifier|key|code|sku|index|record_number)$|"
    r"(^|[_\s-])(id|uuid|identifier|key|code|sku|index|record_number)([_\s-]|$)",
    re.IGNORECASE,
)
_CATEGORY_NAME = re.compile(
    r"(^|[_\s-])(category|class|type|band|grade|level|status)([_\s-]|$)",
    re.IGNORECASE,
)
_DATE_TEXT = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}"
    r"(?:,?\s+\d{4})?|\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\s*$",
    re.IGNORECASE,
)
_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_YEAR_RANGE = re.compile(
    r"^\s*\(?\s*(\d{4})\s*[-–—]\s*(\d{4})?\s*\)?\s*$"
)
_NUMBER = re.compile(
    r"^\s*\(?\s*(?:(?:USD|EUR|GBP|KES|CAD|AUD)\s*)?"
    r"[$€£¥₹]?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"\s*(?:%|[A-Za-z°]+)?\s*\)?\s*$",
    re.IGNORECASE,
)
_RANGE = re.compile(
    r"^\s*\(?\s*[-+]?\d+(?:[.,]\d+)?\s*(?:–|—|\s-\s)"
    r"\s*[-+]?\d+(?:[.,]\d+)?\s*([A-Za-z%°]+)?\s*\)?$"
)
_UNIT = re.compile(
    r"(?:[$€£¥₹]|\b(?:USD|EUR|GBP|KES|CAD|AUD)\b|"
    r"\b(?:kg|g|mg|lb|lbs|cm|mm|km|ft|inch|inches|mi|ml|l|gal|"
    r"min|mins|minute|minutes|sec|secs|second|seconds|hr|hrs|hour|hours|"
    r"day|days|week|weeks|month|months|year|years|°[CF]|"
    r"percent|percentage)\b|(?<=\d)\s*[KMB]\b|%)",
    re.IGNORECASE,
)
_MULTI_VALUE_SPLIT = re.compile(r"\s*[,;|]\s*")
_BOOLEAN_VALUES = {
    "true", "false", "yes", "no", "y", "n", "t", "f", "0", "1",
}


def _column_values(series: pd.Series) -> list[str]:
    return [str(value).strip() for value in series.dropna() if str(value).strip()]


def _numeric_text(value: str) -> bool:
    return bool(_NUMBER.fullmatch(value))


def _examples(values: Iterable[str], limit: int = 3) -> list[str]:
    return list(dict.fromkeys(values))[:limit]


def build_column_meaning_findings(dataset: pd.DataFrame) -> list[dict]:
    """Return reviewable semantic hints without changing the input dataset."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Column meaning analysis requires a pandas DataFrame.")
    if dataset.empty or dataset.shape[1] == 0:
        return []

    findings = []
    for column in dataset.columns:
        series = dataset[column]
        name = str(column)
        values = _column_values(series)
        if not values:
            continue
        non_missing_count = len(values)
        normalized = [value.casefold() for value in values]
        uniqueness = series.nunique(dropna=True) / non_missing_count

        def add_finding(
            kind: str,
            count: int,
            examples: list[str],
            next_check: str,
            detail: str,
        ) -> None:
            coverage = count / non_missing_count
            findings.append({
                "id": f"column_meaning:{kind}:{name}",
                "columns": [name],
                "signal": kind,
                "evidence": {
                    "matching_values": count,
                    "non_missing_values": non_missing_count,
                    "coverage_percent": round(coverage * 100, 1),
                    "examples": examples,
                    "detail": detail,
                },
                "interestingness": round(coverage * 100, 1),
                "suggested_next_check": next_check,
            })

        name_suggests_identifier = bool(_IDENTIFIER_NAME.search(name))
        uuid_count = sum(bool(_UUID.fullmatch(value)) for value in values)
        sequence_count = sum(bool(re.fullmatch(r"\d{6,}", value)) for value in values)
        identifier_count = max(uuid_count, sequence_count)
        if name_suggests_identifier:
            add_finding(
                "identifier-like field",
                non_missing_count,
                _examples(values),
                "Confirm the business key and exclude this field from analysis or modeling if it only identifies records.",
                "The column name suggests an identifier.",
            )
        elif uniqueness >= 0.9 and identifier_count / non_missing_count >= 0.8:
            add_finding(
                "identifier-like values",
                identifier_count,
                _examples(
                    value for value in values
                    if _UUID.fullmatch(value) or re.fullmatch(r"\d{6,}", value)
                ),
                "Confirm whether these values are record identifiers before treating them as measurements.",
                "Most values are unique, long numeric codes, or UUIDs.",
            )

        boolean_count = sum(value in _BOOLEAN_VALUES for value in normalized)
        if boolean_count == non_missing_count and len(set(normalized)) <= 2:
            add_finding(
                "boolean-like values",
                boolean_count,
                _examples(values),
                "Confirm the true/false meaning and standardize labels if needed.",
                "All observed values use a common two-state representation.",
            )

        year_range_matches = []
        for value in values:
            match = _YEAR_RANGE.fullmatch(value)
            if not match:
                continue
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else None
            if 1000 <= start <= 9999 and (end is None or start <= end <= 9999):
                year_range_matches.append(value)
        if year_range_matches:
            add_finding(
                "year or year-range text",
                len(year_range_matches),
                _examples(year_range_matches),
                "Decide whether each cell represents a year, a start/end period, or an open-ended date range before extracting dates.",
                "Year values or ranges are stored as text and may need a domain-specific parser.",
            )

        date_text_values = [value for value in values if _DATE_TEXT.fullmatch(value)]
        if (
            date_text_values
            and len(date_text_values) / non_missing_count >= 0.8
        ):
            parsed_dates = pd.to_datetime(
                pd.Series(values, dtype="string"),
                format="mixed",
                errors="coerce",
                utc=True,
            )
            valid_date_count = int(parsed_dates.notna().sum())
            if valid_date_count / non_missing_count >= 0.8:
                add_finding(
                    "date-like text",
                    valid_date_count,
                    _examples(
                        value for value, parsed in zip(values, parsed_dates)
                        if pd.notna(parsed)
                    ),
                    "Review ambiguous date formats and timezone assumptions before parsing this field as dates.",
                    "Most populated values match common date formats and parse as timestamps.",
                )

        numeric_matches = [value for value in values if _numeric_text(value)]
        if numeric_matches and len(numeric_matches) / non_missing_count >= 0.8:
            unit_matches = [value for value in numeric_matches if _UNIT.search(value)]
            if unit_matches and len(unit_matches) / len(numeric_matches) >= 0.8:
                add_finding(
                    "numeric values with units",
                    len(unit_matches),
                    _examples(unit_matches),
                    "Confirm the unit and scale, then convert values on a copy before numeric analysis.",
                    "Text values consistently contain numeric quantities and unit or currency markers.",
                )
            elif (
                series.dtype == object
                or pd.api.types.is_string_dtype(series.dtype)
                or pd.api.types.is_categorical_dtype(series.dtype)
            ):
                if name.casefold() in {"year", "yr", "fiscal_year", "calendar_year"}:
                    signal = "calendar-year values stored as text"
                    next_check = "Confirm these are calendar years rather than numeric measurements, then parse them as dates."
                elif series.nunique(dropna=True) <= 20 and (
                    uniqueness <= 0.2
                    or (
                        bool(_CATEGORY_NAME.search(name))
                        and uniqueness <= 0.8
                    )
                ):
                    signal = "number-like categories"
                    next_check = "Confirm whether the numbers are labels or quantities before summarizing or modeling them numerically."
                else:
                    signal = "numeric values stored as text"
                    next_check = "Review parse failures and formatting, then convert a copy to a numeric type if appropriate."
                add_finding(
                    signal,
                    len(numeric_matches),
                    _examples(numeric_matches),
                    next_check,
                    "Most populated values can be read as plain numeric values.",
                )

        range_matches = [
            value for value in values
            if _RANGE.fullmatch(value) and not _YEAR_RANGE.fullmatch(value)
        ]
        if range_matches and len(range_matches) / non_missing_count >= 0.5:
            add_finding(
                "numeric ranges stored as text",
                len(range_matches),
                _examples(range_matches),
                "Confirm what each endpoint means before splitting the range into separate fields.",
                "Cells contain two numeric endpoints rather than one scalar measurement.",
            )

        delimiter_matches = []
        for value in values:
            if _numeric_text(value):
                continue
            parts = [part.strip() for part in _MULTI_VALUE_SPLIT.split(value)]
            if len(parts) >= 2 and all(parts):
                delimiter_matches.append(value)
        if delimiter_matches and len(delimiter_matches) / non_missing_count >= 0.3:
            add_finding(
                "multi-value cells",
                len(delimiter_matches),
                _examples(delimiter_matches),
                "Confirm whether each cell is a list; consider splitting or normalizing the values before category analysis.",
                "A delimiter separates multiple non-empty values within a cell.",
            )

    return findings
