from typing import Any, TypedDict, List, Optional


class AgentState(TypedDict, total=False):
    raw_data: Optional[Any]
    profile: Optional[dict]
    cleaned_data: Optional[Any]
    analysis: Optional[dict]
    errors: List[str]
    message: str
    dataset_path: str
    eda_report: dict
    cleaning_proposals: str
    cleaning_code: str
    human_approved: bool
    status: str


class DataProfile(TypedDict):
    columns: List[str]
    row_count: int
    dtypes: dict
    null_counts: dict
    summary: dict
