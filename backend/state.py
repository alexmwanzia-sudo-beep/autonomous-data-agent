from typing import Any, TypedDict, Optional


class AgentState(TypedDict, total=False):
    raw_data: Optional[Any]
    profile: Optional[dict]
    cleaned_data: Optional[Any]
    analysis: Optional[dict]
    errors: list[str]
    message: str
    dataset_path: str
    cleaning_proposals: str
    cleaning_code: str
    human_approved: bool
    status: str
