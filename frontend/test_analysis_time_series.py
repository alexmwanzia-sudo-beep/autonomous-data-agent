import numpy as np
import pandas as pd

from analysis_time_series import analyze_time_series


def test_time_series_reports_trend_seasonality_and_numeric_drift():
    dates = pd.date_range("2024-01-01", periods=180, freq="D", tz="UTC")
    values = np.arange(180, dtype=float) + np.tile([0, 20, 40, 60, 80, 100, 120], 26)[:180]
    frame = pd.DataFrame({"date": dates, "sales": values})

    result = analyze_time_series(
        frame,
        frame["date"],
        measure_column="sales",
        aggregation="Mean",
        frequency="D",
    )

    assert result["status"] == "complete"
    assert result["trend"]["status"] == "complete"
    assert result["trend"]["slope_per_period"] > 0
    assert result["seasonality"]["day_of_week"]["status"] == "complete"
    assert result["numeric_drift"]["status"] == "complete"
    assert result["numeric_drift"]["late_median"] > result["numeric_drift"]["early_median"]


def test_count_series_exposes_empty_periods_and_categorical_drift():
    dates = list(pd.date_range("2024-01-01", periods=90, freq="D", tz="UTC"))
    observed_dates = dates[:30] + dates[60:]
    category = ["old"] * 30 + ["new"] * 30
    frame = pd.DataFrame({
        "date": observed_dates,
        "segment": category,
    })

    result = analyze_time_series(
        frame,
        frame["date"],
        frequency="D",
        categorical_column="segment",
    )

    assert len(result["period_series"]) == 90
    assert int((result["period_series"]["value"] == 0).sum()) == 30
    assert result["categorical_drift"]["status"] == "complete"
    assert result["categorical_drift"]["effect_size"] > 0.9


def test_time_series_empty_dates_and_invalid_options_are_handled():
    frame = pd.DataFrame({
        "date": [None, None],
        "measure": [1, 2],
    })

    result = analyze_time_series(
        frame,
        frame["date"],
        measure_column="measure",
        aggregation="Mean",
    )
    assert result["status"] == "No valid timestamps and values are available."

    try:
        analyze_time_series(frame, frame["date"], frequency="hourly")
    except ValueError as error:
        assert "Frequency" in str(error)
    else:
        raise AssertionError("Unsupported frequency should be rejected.")
