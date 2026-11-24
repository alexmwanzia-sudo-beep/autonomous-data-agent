import ast
import re
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class DataProfiler:
    """Generate a JSON-safe, LLM-oriented profile for a Pandas DataFrame."""

    _QUASI_CONSTANT_THRESHOLD = 0.95
    _CORRELATION_THRESHOLD = 0.85
    _DATETIME_PARSE_THRESHOLD = 0.8
    _MAX_EXAMPLES = 5
    _DECORATED_NUMBER = re.compile(
        r"^[\s]*\(?\s*(?:(?:USD|EUR|GBP|JPY|CAD|AUD|INR|CHF)\s*)?"
        r"(?:[$€£¥₹]\s*)?[+-]?(?:\d[\d.,'’\s]*\d|\d|\.\d+)"
        r"\s*(?:%|USD|EUR|GBP|JPY|CAD|AUD|INR|CHF)?\s*\)?[\s]*$",
        re.IGNORECASE,
    )
    _CURRENCY_CODES = ("USD", "EUR", "GBP", "JPY", "CAD", "AUD", "INR", "CHF")

    def __init__(
        self,
        correlation_max_columns: int = 50,
        correlation_sample_size: int = 10_000,
        correlation_min_periods: int = 3,
    ) -> None:
        limits = (
            correlation_max_columns,
            correlation_sample_size,
            correlation_min_periods,
        )
        if any(not isinstance(limit, int) or isinstance(limit, bool) for limit in limits):
            raise ValueError("correlation limits must be integers")
        if correlation_max_columns < 2:
            raise ValueError("correlation_max_columns must be at least 2")
        if correlation_sample_size < 2:
            raise ValueError("correlation_sample_size must be at least 2")
        if correlation_min_periods < 2:
            raise ValueError("correlation_min_periods must be at least 2")
        self.correlation_max_columns = correlation_max_columns
        self.correlation_sample_size = correlation_sample_size
        self.correlation_min_periods = correlation_min_periods

    def run_full_profile(self, df: pd.DataFrame) -> dict:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        profile = {
            "metadata": self._profile_metadata(df),
            "data_quality": self._profile_data_quality(df),
            "numeric_stats": self._profile_numeric_stats(df),
            "categorical_stats": self._profile_categorical_stats(df),
            "boolean_stats": self._profile_boolean_stats(df),
            "datetime_stats": self._profile_datetime_stats(df),
            "semantic_inference": self._profile_semantic_inference(df),
            "feature_dynamics": self._profile_feature_dynamics(df),
        }
        return self._to_json_safe(profile)

    def _profile_metadata(self, df: pd.DataFrame) -> dict:
        return {
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "memory_usage_mb": float(df.memory_usage(index=True, deep=True).sum() / (1024**2)),
            "dtypes": {
                key: str(dtype)
                for key, dtype in zip(self._column_keys(df), df.dtypes)
            },
            "column_names": self._column_keys(df),
            "statistical_conventions": {
                "missingness_percentage_denominator": "all_rows",
                "numeric_zero_percentage_denominator": "finite_non_missing_values",
                "standard_deviation": "sample (ddof=1)",
                "outlier_method": "IQR fences at 1.5 * IQR",
            },
        }

    def _profile_data_quality(self, df: pd.DataFrame) -> dict:
        missingness = {}
        zero_variance = []
        quasi_constant = []
        primary_key_candidates = []

        column_keys = self._column_keys(df)
        all_missing = []
        uniqueness_ratios = {}
        mixed_type_columns = []
        unsupported_numeric_types = []

        for position, name in enumerate(column_keys):
            series = df.iloc[:, position]
            column_name = name
            missing_count = int(series.isna().sum())
            missingness[column_name] = {
                "count": missing_count,
                "percentage": self._percentage(missing_count, len(df)),
            }

            unique_count = self._safe_nunique(series)
            uniqueness_ratios[column_name] = (
                self._percentage(unique_count, len(df) - missing_count)
                if len(df) > missing_count
                else None
            )
            if len(df) > 0 and missing_count == len(df):
                all_missing.append(column_name)
            if unique_count == 1:
                zero_variance.append(column_name)
            if len(df) and unique_count:
                try:
                    counts = series.value_counts(dropna=True)
                    if len(counts) and float(counts.iloc[0]) / len(df) > self._QUASI_CONSTANT_THRESHOLD:
                        quasi_constant.append(column_name)
                except (TypeError, ValueError):
                    pass

            if pd.api.types.is_object_dtype(series.dtype):
                observed_types = self._observed_types(series)
                if len(observed_types) > 1:
                    mixed_type_columns.append({
                        "column": column_name,
                        "types": observed_types,
                    })
            if pd.api.types.is_complex_dtype(series.dtype):
                unsupported_numeric_types.append(column_name)

            if len(df) > 0 and missing_count == 0 and unique_count == len(df):
                primary_key_candidates.append(column_name)

        try:
            duplicate_count = int(df.duplicated().sum())
        except (TypeError, ValueError):
            row_values = df.apply(
                lambda row: tuple(
                    (type(value).__name__, repr(value))
                    for value in row
                ),
                axis=1,
            )
            duplicate_count = int(row_values.duplicated().sum())

        findings = []
        row_count = len(df)
        for column_name, summary in missingness.items():
            missing_count = summary["count"]
            if not missing_count:
                continue
            percentage = summary["percentage"]
            if percentage >= 50:
                severity = "critical"
            elif percentage >= 20:
                severity = "high"
            elif percentage >= 5:
                severity = "medium"
            else:
                severity = "low"
            findings.append({
                "id": f"missing_values:{column_name}",
                "dimension": "completeness",
                "rule": "missing_values",
                "severity": severity,
                "column": column_name,
                "affected_count": missing_count,
                "affected_percentage": percentage,
                "summary": f"{column_name} contains missing values.",
                "evidence": f"{missing_count} of {row_count} rows are missing ({percentage:.2f}%).",
                "recommendation": (
                    "Confirm whether missingness is expected; define a business rule "
                    "for imputation, exclusion, or preserving an explicit unknown value."
                ),
            })

        for entry in mixed_type_columns:
            findings.append({
                "id": f"mixed_types:{entry['column']}",
                "dimension": "consistency",
                "rule": "mixed_types",
                "severity": "high",
                "column": entry["column"],
                "affected_count": None,
                "affected_percentage": None,
                "summary": f"{entry['column']} contains mixed Python value types.",
                "evidence": ", ".join(entry["types"]),
                "recommendation": (
                    "Inspect the differing values and standardize the column to one "
                    "intended type before analysis."
                ),
            })

        for position, column_name in enumerate(column_keys):
            series = df.iloc[:, position]
            if pd.api.types.is_numeric_dtype(series.dtype) and not (
                pd.api.types.is_bool_dtype(series.dtype)
                or pd.api.types.is_complex_dtype(series.dtype)
            ):
                numeric_values = pd.to_numeric(series, errors="coerce")
                non_finite_count = int(
                    (numeric_values.notna() & ~np.isfinite(numeric_values)).sum()
                )
                if non_finite_count:
                    findings.append({
                        "id": f"non_finite_values:{column_name}",
                        "dimension": "validity",
                        "rule": "non_finite_numeric",
                        "severity": "high",
                        "column": column_name,
                        "affected_count": non_finite_count,
                        "affected_percentage": self._percentage(non_finite_count, row_count),
                        "summary": f"{column_name} contains infinite numeric values.",
                        "evidence": f"{non_finite_count} non-finite value(s).",
                        "recommendation": (
                            "Replace or explicitly handle positive and negative infinity "
                            "before computing statistics or fitting models."
                        ),
                    })

            if (
                pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                string_values = series.dropna()
                string_values = string_values[
                    string_values.map(lambda value: isinstance(value, str))
                ]
                whitespace_count = int(
                    string_values.map(lambda value: value != value.strip()).sum()
                )
                if whitespace_count:
                    findings.append({
                        "id": f"surrounding_whitespace:{column_name}",
                        "dimension": "consistency",
                        "rule": "surrounding_whitespace",
                        "severity": "low",
                        "column": column_name,
                        "affected_count": whitespace_count,
                        "affected_percentage": self._percentage(
                            whitespace_count, row_count
                        ),
                        "summary": f"{column_name} contains leading or trailing whitespace.",
                        "evidence": f"{whitespace_count} string value(s) contain surrounding whitespace.",
                        "recommendation": (
                            "Review affected values and trim whitespace if it is not "
                            "meaningful in this field."
                        ),
                    })

        if duplicate_count:
            findings.append({
                "id": "duplicate_rows",
                "dimension": "uniqueness",
                "rule": "exact_duplicate_rows",
                "severity": "low",
                "column": None,
                "affected_count": duplicate_count,
                "affected_percentage": self._percentage(duplicate_count, row_count),
                "summary": "Exact duplicate rows were found.",
                "evidence": (
                    f"{duplicate_count} duplicate row(s) beyond the first occurrence."
                ),
                "recommendation": (
                    "Confirm whether repeated records are valid. If records should be "
                    "unique, identify the business key before deduplicating."
                ),
            })

        for column_name in zero_variance:
            findings.append({
                "id": f"constant_column:{column_name}",
                "dimension": "usability",
                "rule": "zero_variance",
                "severity": "low",
                "column": column_name,
                "affected_count": row_count,
                "affected_percentage": 100.0 if row_count else 0.0,
                "summary": f"{column_name} has only one non-missing value.",
                "evidence": "The column has zero observed variance.",
                "recommendation": (
                    "Confirm the column is intended to be constant; it may add no "
                    "analytical or modeling information."
                ),
            })

        severity_counts = {
            severity: sum(
                finding["severity"] == severity for finding in findings
            )
            for severity in ("critical", "high", "medium", "low")
        }

        return {
            "duplicate_row_count": duplicate_count,
            "missingness": missingness,
            "all_missing_columns": all_missing,
            "zero_variance_columns": zero_variance,
            "quasi_constant_columns": quasi_constant,
            "primary_key_candidates": primary_key_candidates,
            "uniqueness_ratio_percentage": uniqueness_ratios,
            "mixed_type_columns": mixed_type_columns,
            "unsupported_numeric_types": unsupported_numeric_types,
            "quality_findings": findings,
            "quality_finding_counts": severity_counts,
            "quality_assessment_notes": [
                "Findings are deterministic screening heuristics, not proof that data is incorrect.",
                "Missingness severity defaults: low <5%, medium 5-<20%, high 20-<50%, critical >=50%.",
                "Accuracy, timeliness, and business-specific validity require user-defined expectations and are not inferred.",
            ],
        }

    def _profile_numeric_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for position, name in enumerate(self._column_keys(df)):
            series = df.iloc[:, position]
            if (
                not pd.api.types.is_numeric_dtype(series.dtype)
                or pd.api.types.is_bool_dtype(series.dtype)
                or pd.api.types.is_complex_dtype(series.dtype)
            ):
                continue

            values = pd.to_numeric(series, errors="coerce")
            finite_mask = values.map(
                lambda value: pd.notna(value) and bool(np.isfinite(value))
            )
            finite = values[finite_mask]
            column_name = name
            missing_count = int(series.isna().sum())
            non_finite_count = int(values.notna().sum() - finite_mask.sum())
            if finite.empty:
                stats[column_name] = {
                    "valid_count": 0,
                    "missing_count": missing_count,
                    "non_finite_count": non_finite_count,
                    "mean": None,
                    "median": None,
                    "min": None,
                    "max": None,
                    "standard_deviation": None,
                    "standard_deviation_ddof": 1,
                    "outlier_count": None,
                    "skewness": None,
                    "kurtosis": None,
                    "zero_percentage": None,
                }
                continue

            q1 = finite.quantile(0.25)
            q3 = finite.quantile(0.75)
            iqr = q3 - q1
            outlier_count = int(((finite < q1 - 1.5 * iqr) | (finite > q3 + 1.5 * iqr)).sum())
            stats[column_name] = {
                "valid_count": int(len(finite)),
                "missing_count": missing_count,
                "non_finite_count": non_finite_count,
                "mean": finite.mean(),
                "median": finite.median(),
                "min": finite.min(),
                "max": finite.max(),
                "standard_deviation": finite.std(),
                "standard_deviation_ddof": 1,
                "outlier_count": outlier_count,
                "skewness": finite.skew(),
                "kurtosis": finite.kurt(),
                "zero_percentage": self._percentage(int((finite == 0).sum()), len(finite)),
            }
        return stats

    def _profile_categorical_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for position, name in enumerate(self._column_keys(df)):
            series = df.iloc[:, position]
            if not (
                pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                continue

            column_name = name
            try:
                cardinality = self._safe_nunique(series)
                top_values = [
                    {
                        "value": value,
                        "count": int(count),
                        "percentage_of_non_missing": self._percentage(
                            int(count), int(series.notna().sum())
                        ),
                    }
                    for value, count in series.value_counts(dropna=True).head(3).items()
                ]
                examples = series.dropna().drop_duplicates().head(self._MAX_EXAMPLES).tolist()
            except (TypeError, ValueError):
                cardinality = 0
                top_values = []
                examples = []

            non_null = series.dropna()
            has_whitespace = False
            try:
                has_whitespace = bool(
                    non_null.map(
                        lambda value: isinstance(value, str) and value != value.strip()
                    ).any()
                )
            except (TypeError, ValueError):
                pass

            stats[column_name] = {
                "cardinality": cardinality,
                "missing_count": int(series.isna().sum()),
                "top_values": top_values,
                "distinct_value_examples": examples,
                "has_whitespace_anomalies": has_whitespace,
            }
        return stats

    def _profile_boolean_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for position, name in enumerate(self._column_keys(df)):
            series = df.iloc[:, position]
            if not pd.api.types.is_bool_dtype(series.dtype):
                continue
            value_counts = series.value_counts(dropna=True)
            stats[name] = {
                "true_count": int(value_counts.get(True, 0)),
                "false_count": int(value_counts.get(False, 0)),
                "missing_count": int(series.isna().sum()),
            }
        return stats

    def _profile_datetime_stats(self, df: pd.DataFrame) -> dict:
        stats = {}
        for position, name in enumerate(self._column_keys(df)):
            series = df.iloc[:, position]
            if not pd.api.types.is_datetime64_any_dtype(series.dtype):
                continue
            valid = series.dropna()
            stats[name] = {
                "valid_count": int(len(valid)),
                "missing_count": int(series.isna().sum()),
                "min": valid.min() if not valid.empty else None,
                "max": valid.max() if not valid.empty else None,
                "timezone": str(series.dt.tz) if series.dt.tz is not None else None,
            }
        return stats

    def _profile_semantic_inference(self, df: pd.DataFrame) -> dict:
        hidden_numerics = []
        hidden_booleans = []
        hidden_datetimes = []
        diagnostics = {}

        for position, name in enumerate(self._column_keys(df)):
            series = df.iloc[:, position]
            dtype = series.dtype
            column_name = name
            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
            ):
                non_null = series.dropna()
                numeric_result = self._decorated_number_diagnostics(non_null)
                datetime_result = self._datetime_diagnostics(non_null)
                if numeric_result["detected"]:
                    hidden_numerics.append(column_name)
                if datetime_result["detected"]:
                    hidden_datetimes.append(column_name)
                if numeric_result["sampled_count"] or datetime_result["sampled_count"]:
                    diagnostics[column_name] = {
                        "decorated_numeric": numeric_result,
                        "datetime": datetime_result,
                    }

            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or pd.api.types.is_integer_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
            ) and self._safe_nunique(series) == 2:
                hidden_booleans.append(column_name)

        return {
            "hidden_numerics": hidden_numerics,
            "hidden_booleans": hidden_booleans,
            "hidden_datetimes": hidden_datetimes,
            "detection_details": diagnostics,
        }

    def _profile_feature_dynamics(self, df: pd.DataFrame) -> dict:
        numeric_positions = [
            position
            for position, dtype in enumerate(df.dtypes)
            if (
                pd.api.types.is_numeric_dtype(dtype)
                and not pd.api.types.is_bool_dtype(dtype)
                and not pd.api.types.is_complex_dtype(dtype)
            )
        ]
        selected_positions = numeric_positions[:self.correlation_max_columns]
        sample = df.iloc[:, selected_positions]
        was_sampled = len(sample) > self.correlation_sample_size
        if was_sampled:
            sample = sample.sample(n=self.correlation_sample_size, random_state=0)
        numeric_sample = sample.apply(pd.to_numeric, errors="coerce")
        numeric_sample = numeric_sample.replace([np.inf, -np.inf], np.nan)
        column_keys = self._column_keys(df)
        pairs = []
        correlations = numeric_sample.corr(
            method="pearson",
            min_periods=self.correlation_min_periods,
        )
        for left_index, left_position in enumerate(selected_positions):
            for right_index in range(left_index + 1, len(selected_positions)):
                correlation = correlations.iat[left_index, right_index]
                if (
                    pd.notna(correlation)
                    and abs(float(correlation)) > self._CORRELATION_THRESHOLD
                ):
                    pair_sample = numeric_sample.iloc[:, [left_index, right_index]].dropna()
                    pairs.append({
                        "column_1": column_keys[left_position],
                        "column_2": column_keys[selected_positions[right_index]],
                        "correlation": float(correlation),
                        "pair_count": int(len(pair_sample)),
                    })
        return {
            "high_correlation_pairs": pairs,
            "method": "pearson",
            "absolute_threshold": self._CORRELATION_THRESHOLD,
            "columns_profiled": int(len(selected_positions)),
            "profiled_column_names": [
                column_keys[position] for position in selected_positions
            ],
            "columns_omitted": int(len(numeric_positions) - len(selected_positions)),
            "rows_sampled": int(len(sample)),
            "was_sampled": was_sampled,
            "minimum_pair_count": self.correlation_min_periods,
        }

    @staticmethod
    def _safe_nunique(series: pd.Series) -> int:
        try:
            return int(series.nunique(dropna=True))
        except (TypeError, ValueError):
            try:
                return int(series.dropna().map(repr).nunique())
            except (TypeError, ValueError):
                return 0

    @staticmethod
    def _observed_types(series: pd.Series) -> list[str]:
        counts = {}
        for value in series.dropna():
            type_name = type(value).__name__
            counts[type_name] = counts.get(type_name, 0) + 1
        return [
            f"{type_name} ({count})"
            for type_name, count in sorted(counts.items())
        ]

    @staticmethod
    def _column_keys(df: pd.DataFrame) -> list[str]:
        labels = [str(name) for name in df.columns]
        label_counts = {}
        for label in labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        reserved = set(labels)
        used = set()
        keys = []
        for position, label in enumerate(labels):
            if label_counts[label] == 1:
                candidate = label
            else:
                candidate = f"{label} [column {position + 1}]"
            base = candidate
            suffix = 2
            while candidate in used or (
                label_counts[label] > 1
                and candidate in reserved
                and label_counts.get(candidate, 0) == 1
            ):
                candidate = f"{base} ({suffix})"
                suffix += 1
            used.add(candidate)
            keys.append(candidate)
        return keys

    @staticmethod
    def _percentage(count: int, total: int) -> Optional[float]:
        return float(count * 100.0 / total) if total else 0.0

    @classmethod
    def _decorated_number_diagnostics(cls, series: pd.Series) -> dict:
        sample = cls._sample_values(series)
        candidates = []
        for value in sample:
            if not isinstance(value, str) or not cls._DECORATED_NUMBER.fullmatch(value.strip()):
                continue
            has_format_marker = any(
                marker in value
                for marker in ("$", "€", "£", "¥", "₹", ",", "%")
            )
            has_currency_code = any(
                re.search(rf"\b{code}\b", value, flags=re.IGNORECASE)
                for code in cls._CURRENCY_CODES
            )
            if has_format_marker or has_currency_code:
                candidates.append(value.strip())
        parsed_count = sum(
            cls._parse_decorated_number(value) is not None
            for value in candidates
        )
        ratio = parsed_count / len(candidates) if candidates else 0.0
        return {
            "detected": bool(candidates) and ratio >= cls._DATETIME_PARSE_THRESHOLD,
            "sampled_count": int(len(sample)),
            "decorated_value_count": int(len(candidates)),
            "parseable_count": int(parsed_count),
            "parseable_ratio": float(ratio),
        }



    @classmethod
    def _parse_decorated_number(cls, value: str) -> Optional[float]:
        text = value.strip()
        negative = text.startswith("(") and text.endswith(")")
        if negative:
            text = text[1:-1].strip()
        for symbol in ("$", "€", "£", "¥", "₹"):
            text = text.replace(symbol, "")
        for code in cls._CURRENCY_CODES:
            text = re.sub(rf"\b{code}\b", "", text, flags=re.IGNORECASE)
        text = text.replace("%", "").replace(" ", "").replace("'", "").replace("’", "")
        if "," in text and "." in text:
            decimal_separator = "," if text.rfind(",") > text.rfind(".") else "."
            grouping_separator = "." if decimal_separator == "," else ","
            text = text.replace(grouping_separator, "")
            if decimal_separator == ",":
                text = text.replace(",", ".")
        elif "," in text:
            tail = text.rsplit(",", 1)[-1]
            if len(tail) in (1, 2):
                text = text.replace(",", ".")
            else:
                text = text.replace(",", "")
        elif text.count(".") > 1:
            last_separator = text.rfind(".")
            tail = text[last_separator + 1:]
            if len(tail) in (1, 2):
                text = text[:last_separator].replace(".", "") + "." + tail
            else:
                text = text.replace(".", "")
        try:
            result = float(text)
            if not np.isfinite(result):
                return None
            return -result if negative else result
        except (TypeError, ValueError, OverflowError):
            return None

    @classmethod
    def _datetime_diagnostics(cls, series: pd.Series) -> dict:
        sample = cls._sample_values(series)
        if sample.empty:
            return {
                "detected": False,
                "sampled_count": 0,
                "parseable_count": 0,
                "parseable_ratio": 0.0,
            }
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            parsed_count = int(parsed.notna().sum())
        except (TypeError, ValueError, OverflowError):
            parsed_count = 0
        ratio = parsed_count / len(sample)
        return {
            "detected": parsed_count > 0 and ratio >= cls._DATETIME_PARSE_THRESHOLD,
            "sampled_count": int(len(sample)),
            "parseable_count": parsed_count,
            "parseable_ratio": float(ratio),
        }

    @staticmethod
    def _sample_values(series: pd.Series, limit: int = 100) -> pd.Series:
        if len(series) <= limit:
            return series
        positions = np.linspace(0, len(series) - 1, num=limit, dtype=int)
        return series.iloc[positions]

    @classmethod
    def _to_json_safe(cls, value: Any) -> Any:
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, dict):
            return {str(key): cls._to_json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._to_json_safe(item) for item in value]
        if isinstance(value, np.generic):
            return cls._to_json_safe(value.item())
        if isinstance(value, (pd.Timestamp, pd.Timedelta)):
            return value.isoformat()
        if isinstance(value, float):
            return value if np.isfinite(value) else None
        if isinstance(value, (str, int, bool)):
            return value
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return str(value)

ALLOWED_AST_NODES = {
    ast.Expression,
    ast.Call,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.IfExp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Subscript,
    ast.Slice,
    ast.Assign,
    ast.AugAssign,
    ast.FunctionDef,
    ast.Return,
    ast.For,
    ast.While,
    ast.If,
    ast.Pass,
    ast.keyword,
}


def safe_execute_python(code: str, env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a limited Python expression in a controlled environment."""
    if env is None:
        env = {}

    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, tuple(ALLOWED_AST_NODES)):
            raise ValueError(f"Unsupported code element: {type(node).__name__}")

    exec(code, {"__builtins__": {"sum": sum, "len": len, "min": min, "max": max, "round": round}}, env)
    return {"status": "success", "result": env}


def safe_execute_sql(query: str, connection: Any) -> Dict[str, Any]:
    """Run SQL safely using a DB-API connection."""
    cursor = connection.cursor()
    try:
        cursor.execute(query)
        rows = cursor.fetchall()
        return {"status": "success", "rows": rows, "row_count": len(rows)}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        cursor.close()
