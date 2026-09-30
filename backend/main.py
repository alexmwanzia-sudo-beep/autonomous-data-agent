import os
import tempfile
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from graph import build_graph

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

app = FastAPI(title="Autonomous Data Agent")
agent_graph = build_graph()


class DataRequest(BaseModel):
    data: list[dict] = Field(min_length=1)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Autonomous Data Agent is running."}


@app.post("/run")
def run_agent(request: DataRequest):
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as csv_file:
        dataset_path = csv_file.name

    try:
        pd.DataFrame(request.data).to_csv(dataset_path, index=False)
        state = {"dataset_path": dataset_path, "raw_data": request.data}
        result = agent_graph.invoke(state, config=config)
        return {"thread_id": thread_id, "result": result}
    finally:
        os.unlink(dataset_path)


@app.post("/approve")
def approve_agent(request: ApprovalRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    agent_graph.update_state(config, {"human_approved": request.approved})
    result = agent_graph.invoke(None, config=config)
    return {"thread_id": request.thread_id, "result": result}
