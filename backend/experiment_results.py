"""Versioned contract for model experiment results returned from Colab."""

from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)


MetricValues = dict[
    str,
    Annotated[float, Field(allow_inf_nan=False)],
]


class ResultsModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
        protected_namespaces=(),
    )


class DatasetFingerprint(ResultsModel):
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the exact cleaned dataset file used for training.",
    )
    row_count: int = Field(gt=0)
    feature_count: int = Field(gt=0, description="Predictor count, excluding target.")


class EnvironmentInfo(ResultsModel):
    python_version: str = Field(min_length=1, max_length=50)
    packages: dict[str, str] = Field(min_length=1)


class ValidationPlan(ResultsModel):
    strategy: Literal[
        "holdout",
        "stratified_k_fold",
        "k_fold",
        "group_k_fold",
        "time_series_split",
    ]
    fold_count: int | None = Field(default=None, ge=2)
    test_fraction: float | None = Field(default=None, gt=0, lt=0.5)
    group_column: str | None = None
    time_column: str | None = None

    @model_validator(mode="after")
    def validate_strategy_settings(self):
        if self.strategy in {"stratified_k_fold", "k_fold", "group_k_fold", "time_series_split"}:
            if self.fold_count is None:
                raise ValueError("Cross-validation strategies require fold_count.")
        if self.strategy == "holdout" and self.test_fraction is None:
            raise ValueError("Holdout validation requires test_fraction.")
        if self.strategy == "group_k_fold" and not self.group_column:
            raise ValueError("Group k-fold validation requires group_column.")
        if self.strategy == "time_series_split" and not self.time_column:
            raise ValueError("Time-series validation requires time_column.")
        return self


class ProblemDefinition(ResultsModel):
    objective: str = Field(min_length=1, max_length=2000)
    task_type: Literal["classification", "regression"]
    target: str = Field(min_length=1, max_length=200)
    primary_metric: str = Field(min_length=1, max_length=100)
    validation: ValidationPlan
    random_seed: int = Field(ge=0)


class FoldResult(ResultsModel):
    fold: int = Field(ge=1)
    train_rows: int = Field(gt=0)
    validation_rows: int = Field(gt=0)
    train_metrics: MetricValues
    validation_metrics: MetricValues
    fit_seconds: float = Field(ge=0, allow_inf_nan=False)


class LearningCurvePoint(ResultsModel):
    training_rows: int = Field(gt=0)
    train_metrics: MetricValues
    validation_metrics: MetricValues


class ClassCount(ResultsModel):
    label: str = Field(min_length=1, max_length=200)
    count: int = Field(ge=0)


class ClassMetric(ResultsModel):
    label: str = Field(min_length=1, max_length=200)
    precision: float = Field(ge=0, le=1, allow_inf_nan=False)
    recall: float = Field(ge=0, le=1, allow_inf_nan=False)
    f1: float = Field(ge=0, le=1, allow_inf_nan=False)
    support: int = Field(ge=0)


class PredictionSummary(ResultsModel):
    prediction_count: int = Field(ge=0)
    class_counts: list[ClassCount] = Field(default_factory=list)
    class_metrics: list[ClassMetric] = Field(default_factory=list)
    residual_metrics: MetricValues = Field(default_factory=dict)


class FeatureImportance(ResultsModel):
    feature: str = Field(min_length=1, max_length=200)
    method: Literal["permutation", "gain", "coefficient", "other"]
    importance: float = Field(allow_inf_nan=False)


class PreprocessingStep(ResultsModel):
    transformer: str = Field(min_length=1, max_length=100)
    columns: list[str] = Field(max_length=500)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    fit_scope: Literal["training_data_only"]


class SliceMetric(ResultsModel):
    slice_column: str = Field(min_length=1, max_length=200)
    slice_value: str = Field(min_length=1, max_length=200)
    row_count: int = Field(gt=0)
    metrics: MetricValues


class ModelRun(ResultsModel):
    run_id: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=200)
    model_role: Literal[
        "dummy_baseline",
        "linear_baseline",
        "tuned_tree",
        "deep_learning",
        "other",
    ]
    status: Literal["complete", "failed"]
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    preprocessing: list[PreprocessingStep] = Field(default_factory=list)
    train_metrics: MetricValues = Field(default_factory=dict)
    validation_metrics: MetricValues = Field(default_factory=dict)
    test_metrics: MetricValues = Field(default_factory=dict)
    folds: list[FoldResult] = Field(default_factory=list)
    learning_curve: list[LearningCurvePoint] = Field(default_factory=list)
    prediction_summary: PredictionSummary | None = None
    feature_importances: list[FeatureImportance] = Field(default_factory=list)
    slice_metrics: list[SliceMetric] = Field(default_factory=list)
    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    failure_reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_run_status(self):
        if self.status == "failed" and not self.failure_reason:
            raise ValueError("Failed runs require failure_reason.")
        if self.status == "complete" and self.failure_reason:
            raise ValueError("Completed runs cannot include failure_reason.")
        return self


class ExperimentResults(ResultsModel):
    """Aggregate-only JSON output; never include row-level predictions."""

    schema_version: Literal["1.0.0"]
    experiment_id: str = Field(min_length=1, max_length=100)
    generated_at: AwareDatetime
    dataset: DatasetFingerprint
    environment: EnvironmentInfo
    problem: ProblemDefinition
    runs: list[ModelRun] = Field(min_length=1, max_length=50)
