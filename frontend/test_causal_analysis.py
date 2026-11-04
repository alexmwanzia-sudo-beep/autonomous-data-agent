import numpy as np
import pandas as pd
import pytest

from causal_analysis import map_conditional_target_relationships


def test_numeric_target_maps_adjusted_association_and_suppresses_proxy():
    rng = np.random.default_rng(13)
    confounder = rng.normal(size=600)
    target = 2 * confounder + rng.normal(scale=0.5, size=600)
    proxy = confounder + rng.normal(scale=0.08, size=600)
    independent = rng.normal(size=600)
    frame = pd.DataFrame({
        "target": target,
        "confounder": confounder,
        "proxy": proxy,
        "independent": independent,
    })

    result = map_conditional_target_relationships(frame, "target")
    by_feature = {row["Feature"]: row for row in result["results"]}

    assert by_feature["confounder"]["FDR q-value"] < 0.05
    assert by_feature["proxy"]["FDR q-value"] > 0.05
    assert by_feature["independent"]["FDR q-value"] > 0.05
    assert [edge["source"] for edge in result["edges"]] == ["confounder"]


def test_categorical_target_compares_features_conditionally():
    rng = np.random.default_rng(5)
    size = 300
    driver = rng.integers(0, 2, size=size)
    target = np.where(rng.random(size) < np.where(driver, 0.9, 0.1), "yes", "no")
    noise = rng.integers(0, 2, size=size)
    frame = pd.DataFrame({"target": target, "driver": driver, "noise": noise})

    result = map_conditional_target_relationships(frame, "target")
    by_feature = {row["Feature"]: row for row in result["results"]}

    assert by_feature["driver"]["FDR q-value"] < 0.05
    assert by_feature["noise"]["FDR q-value"] > 0.05
    assert result["target_type"] == "categorical"


def test_map_rejects_unknown_and_high_cardinality_targets():
    frame = pd.DataFrame({
        "target": [f"id-{value}" for value in range(20)],
        "feature": range(20),
    })

    with pytest.raises(ValueError, match="Unknown target"):
        map_conditional_target_relationships(frame, "missing")
    with pytest.raises(ValueError, match="more than"):
        map_conditional_target_relationships(frame, "target")
