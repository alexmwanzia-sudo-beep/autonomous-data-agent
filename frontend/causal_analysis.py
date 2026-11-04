"""Target-focused conditional association analysis for exploratory DAGs."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError


MAX_ROWS = 5_000
MAX_CATEGORIES = 10
MAX_FEATURES = 30


def _is_numeric(series: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
        and not pd.api.types.is_complex_dtype(series.dtype)
    )


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _fit_model(target: pd.Series, design: pd.DataFrame, categorical: bool):
    matrix = sm.add_constant(design, has_constant="add")
    if not categorical:
        return sm.OLS(target.to_numpy(dtype=float), matrix.to_numpy(dtype=float)).fit()
    if target.nunique() == 2:
        return sm.Logit(target.to_numpy(dtype=int), matrix.to_numpy(dtype=float)).fit(
            disp=False,
            maxiter=200,
        )
    return sm.MNLogit(target.to_numpy(dtype=int), matrix.to_numpy(dtype=float)).fit(
        disp=False,
        maxiter=200,
        method="bfgs",
    )


def map_conditional_target_relationships(
    dataset: pd.DataFrame,
    target_column: str,
    *,
    max_rows: int = MAX_ROWS,
    max_categories: int = MAX_CATEGORIES,
    max_features: int = MAX_FEATURES,
) -> dict:
    """Map features with target associations that persist after adjustment.

    The returned feature-to-target edges are hypotheses conditioned on the
    included observed columns; their direction is an analyst-specified
    convention, not inferred causal direction.
    """
    if target_column not in dataset.columns:
        raise ValueError(f"Unknown target column: {target_column}")
    if max_rows < 3 or max_categories < 2 or max_features < 1:
        raise ValueError("Analysis limits must allow at least 3 rows and 2 categories.")

    target = dataset[target_column]
    target_is_numeric = _is_numeric(target)
    target_is_categorical = _is_categorical(target)
    if not (target_is_numeric or target_is_categorical):
        raise ValueError("Choose a numeric or categorical target.")
    if target_is_categorical and target.nunique(dropna=True) > max_categories:
        raise ValueError(
            f"Target has more than {max_categories} categories; reduce its levels first."
        )

    frame = dataset.loc[target.notna()].copy()
    if target_is_numeric:
        frame[target_column] = pd.to_numeric(frame[target_column], errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_column])
        frame[target_column] = frame[target_column].astype(float)
    else:
        frame[target_column] = frame[target_column].astype("object")
    sampled = len(frame) > max_rows
    if sampled:
        frame = frame.sample(n=max_rows, random_state=42)
    if len(frame) < 3:
        raise ValueError("At least three rows with a non-missing target are required.")

    target_labels = None
    if target_is_categorical:
        target_labels = list(pd.unique(frame[target_column]))
        target_codes = pd.Categorical(
            frame[target_column], categories=target_labels
        ).codes
        frame[target_column] = target_codes
        if len(target_labels) < 2:
            raise ValueError("The target must contain at least two categories.")

    encoded_blocks = {}
    skipped = {}
    for column in dataset.columns:
        if column == target_column:
            continue
        series = frame[column]
        if _is_numeric(series):
            values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            if values.notna().sum() == 0:
                skipped[str(column)] = "No usable numeric values."
                continue
            values = values.fillna(values.median()).astype(float)
            scale = values.std(ddof=0)
            if not np.isfinite(scale) or scale == 0:
                skipped[str(column)] = "Constant feature."
                continue
            encoded_blocks[str(column)] = (
                (values - values.mean()) / scale
            ).to_frame(name=f"feature_{len(encoded_blocks)}")
        elif _is_categorical(series):
            cardinality = series.nunique(dropna=True)
            if cardinality > max_categories:
                skipped[str(column)] = (
                    f"More than {max_categories} categories; not encoded."
                )
                continue
            values = series.astype("object").where(series.notna(), "(missing)")
            if values.nunique() < 2:
                skipped[str(column)] = "Constant feature."
                continue
            encoded = pd.get_dummies(
                values,
                prefix=f"feature_{len(encoded_blocks)}",
                drop_first=True,
                dtype=float,
            )
            if encoded.shape[1]:
                encoded.index = frame.index
                encoded_blocks[str(column)] = encoded
        else:
            skipped[str(column)] = "Unsupported feature type."

    feature_names = list(encoded_blocks)
    if len(feature_names) > max_features:
        for name in feature_names[max_features:]:
            skipped[name] = f"Feature limit reached ({max_features})."
        feature_names = feature_names[:max_features]
        encoded_blocks = {
            name: encoded_blocks[name] for name in feature_names
        }
    if not feature_names:
        raise ValueError("No supported, varying features are available to analyze.")

    design = pd.concat(
        [encoded_blocks[name] for name in feature_names],
        axis=1,
    ).astype(float)
    # Drop columns that are redundant after encoding to keep nested models estimable.
    independent_columns = []
    current_rank = 0
    for column in design.columns:
        candidate = design[independent_columns + [column]].to_numpy(dtype=float)
        rank = np.linalg.matrix_rank(candidate)
        if rank > current_rank:
            independent_columns.append(column)
            current_rank = rank
    removed_columns = set(design.columns) - set(independent_columns)
    if removed_columns:
        independent_column_set = set(independent_columns)
        encoded_blocks = {
            name: block.loc[:, [
                column for column in block.columns
                if column in independent_column_set
            ]]
            for name, block in encoded_blocks.items()
        }
        for name in feature_names:
            if encoded_blocks[name].empty:
                skipped[name] = "Redundant with other encoded features; not tested."
        feature_names = [
            name for name in feature_names
            if not encoded_blocks[name].empty
        ]
        design = design[independent_columns]
    if not feature_names:
        raise ValueError("Features were redundant after encoding; no estimable model remains.")

    model_target = frame[target_column]
    if target_is_categorical:
        model_target = model_target.astype(int)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full_model = _fit_model(model_target, design, target_is_categorical)
    except (
        ValueError,
        np.linalg.LinAlgError,
        FloatingPointError,
        PerfectSeparationError,
    ) as error:
        raise ValueError(f"The adjusted model could not be estimated: {error}") from error
    if target_is_categorical and not full_model.mle_retvals.get("converged", True):
        raise ValueError(
            "The adjusted categorical model did not converge. Reduce feature "
            "categories or try a larger, better-balanced dataset."
        )

    results = []
    tested_indices = []
    full_residual_df = (
        len(model_target) - np.linalg.matrix_rank(
            sm.add_constant(design, has_constant="add").to_numpy(dtype=float)
        )
        if not target_is_categorical
        else None
    )
    for name in feature_names:
        result = {
            "Feature": name,
            "Test": "Partial F-test" if not target_is_categorical else "Likelihood-ratio test",
            "Effect metric": "Partial R-squared" if not target_is_categorical else "Deviance improvement",
            "Effect size": None,
            "P-value": None,
            "FDR q-value": None,
            "Observations": int(len(frame)),
            "Status": "Deterministic row sample used." if sampled else "",
            "_p_value": None,
        }
        reduced_design = design.drop(columns=encoded_blocks[name].columns)
        degrees_removed = len(encoded_blocks[name].columns)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reduced_model = _fit_model(
                    model_target,
                    reduced_design,
                    target_is_categorical,
                )
            if target_is_categorical:
                if not reduced_model.mle_retvals.get("converged", True):
                    raise ValueError("Reduced categorical model did not converge.")
                statistic = max(
                    0.0,
                    2 * (float(full_model.llf) - float(reduced_model.llf)),
                )
                degrees_freedom = degrees_removed * (
                    len(target_labels) - 1
                )
                if degrees_freedom < 1:
                    raise ValueError("No estimable degrees of freedom for this feature.")
                result["Effect size"] = statistic
                result["_p_value"] = float(
                    stats.chi2.sf(statistic, degrees_freedom)
                )
            else:
                reduced_sse = float(np.sum(np.square(reduced_model.resid)))
                full_sse = float(np.sum(np.square(full_model.resid)))
                if full_residual_df is None or full_residual_df <= 0:
                    raise ValueError("Insufficient residual degrees of freedom.")
                degrees_removed = (
                    np.linalg.matrix_rank(
                        sm.add_constant(design, has_constant="add").to_numpy(dtype=float)
                    )
                    - np.linalg.matrix_rank(
                        sm.add_constant(reduced_design, has_constant="add").to_numpy(dtype=float)
                    )
                )
                if degrees_removed < 1:
                    raise ValueError("No estimable degrees of freedom for this feature.")
                improvement = max(0.0, reduced_sse - full_sse)
                statistic = (improvement / degrees_removed) / (
                    full_sse / full_residual_df
                ) if full_sse > 0 else float("inf")
                result["Effect size"] = (
                    improvement / reduced_sse if reduced_sse > 0 else 0.0
                )
                result["_p_value"] = float(
                    stats.f.sf(statistic, degrees_removed, full_residual_df)
                )
            tested_indices.append(len(results))
        except (
            ValueError,
            TypeError,
            np.linalg.LinAlgError,
            FloatingPointError,
            PerfectSeparationError,
        ) as error:
            result["Status"] = "; ".join(
                item for item in (result["Status"], str(error)) if item
            )
        results.append(result)

    if tested_indices:
        p_values = [results[index]["_p_value"] for index in tested_indices]
        _, adjusted, _, _ = multipletests(p_values, method="fdr_bh")
        for index, q_value in zip(tested_indices, adjusted):
            results[index]["P-value"] = results[index]["_p_value"]
            results[index]["FDR q-value"] = float(q_value)
    for result in results:
        result.pop("_p_value", None)
    results.sort(
        key=lambda item: (
            item["FDR q-value"] is None,
            item["FDR q-value"] if item["FDR q-value"] is not None else 1.0,
        )
    )
    edges = [
        {
            "source": result["Feature"],
            "target": target_column,
            "effect": result["Effect size"],
            "q_value": result["FDR q-value"],
        }
        for result in results
        if result["FDR q-value"] is not None
        and result["FDR q-value"] < 0.05
    ]
    return {
        "target": target_column,
        "target_type": "numeric" if target_is_numeric else "categorical",
        "observations": int(len(frame)),
        "sampled": sampled,
        "results": results,
        "edges": edges,
        "skipped": skipped,
    }
