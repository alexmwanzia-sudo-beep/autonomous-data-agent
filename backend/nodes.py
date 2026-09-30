import os
import re

import pandas as pd
from google.api_core import exceptions as google_exceptions
from langchain_google_genai import ChatGoogleGenerativeAI
from state import AgentState


def profiler_node(state: AgentState) -> AgentState:
    dataset_path = state.get("dataset_path")

    try:
        data = pd.read_csv(dataset_path)
    except FileNotFoundError as error:
        errors = list(state.get("errors", []))
        errors.append(f"Dataset file not found: {dataset_path} ({error})")
        return {"errors": errors, "status": "error"}

    eda_report = {
        "total_rows": len(data),
        "columns": list(data.columns),
        "null_counts": data.isnull().sum().to_dict(),
    }
    return {"eda_report": eda_report, "status": "profiled"}


def hygiene_node(state: AgentState) -> AgentState:
    eda_report = state.get("eda_report", {})
    preferred_model = os.getenv("GOOGLE_GENAI_MODEL", "gemini-3.8-flash")
    candidate_models = [preferred_model, "gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"]
    prompt = f"""Act as a careful data engineer. Review this EDA report:
{eda_report}

Briefly explain the data issues, then provide the exact Python Pandas code needed
to clean the dataset. Consider handling nulls and dropping empty columns. Do not
execute the code. Respond using this exact structure:
EXPLANATION:
<brief explanation>
PYTHON_CODE:
```python
<cleaning code>
```"""

    response = None
    last_error = None

    for model_name in dict.fromkeys(candidate_models):
        try:
            model = ChatGoogleGenerativeAI(model=model_name)
            response = model.invoke(prompt)
            break
        except google_exceptions.NotFound as exc:
            last_error = exc
            continue

    if response is None:
        raise last_error or RuntimeError("Gemini model request failed")

    response_text = str(response.content)
    code_match = re.search(
        r"```(?:python)?\s*(.*?)```", response_text, re.IGNORECASE | re.DOTALL
    )

    if code_match:
        cleaning_code = code_match.group(1).strip()
        cleaning_proposals = response_text[:code_match.start()].strip()
    else:
        cleaning_code = ""
        cleaning_proposals = response_text.strip()

    cleaning_proposals = re.sub(
        r"^EXPLANATION:\s*", "", cleaning_proposals, flags=re.IGNORECASE
    )
    return {
        "cleaning_proposals": cleaning_proposals,
        "cleaning_code": cleaning_code,
        "status": "awaiting_approval",
    }


def executor_node(state: AgentState) -> AgentState:
    # Check if the human clicked "Approve" on the frontend
    if not state.get("human_approved", False):
        return {"status": "rejected"}
    
    # (Future Phase: Send the Python code to the Docker Sandbox here)
    return {"status": "cleaned"}