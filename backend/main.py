import logging
import os
import tempfile
from typing import Any, Literal
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google.api_core.exceptions import GoogleAPIError
from google.genai.errors import APIError as GoogleGenAIAPIError
from pydantic import BaseModel, Field, field_validator
from starlette.requests import Request
from starlette.responses import JSONResponse

from graph import build_graph
from nodes import (
    analysis_chat_node,
    analysis_investigations_node,
    collection_research_chat_node,
    collection_research_node,
    hygiene_node,
    reasoning_node,
)
from tools import DataProfiler

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

logger = logging.getLogger(__name__)
app = FastAPI(title="Autonomous Data Agent")
agent_graph = build_graph()


class DataRequest(BaseModel):
    data: list[dict] = Field(min_length=1)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


class ProfileRequest(BaseModel):
    columns: list[str] = Field(min_length=1)
    rows: list[list[Any]] = Field(min_length=1)


class ProfileAnalysisRequest(BaseModel):
    profile: dict = Field(min_length=1)


class ReasoningRequest(ProfileAnalysisRequest):
    objective: str = Field(min_length=1, max_length=2000)


class CollectionResearchRequest(BaseModel):
    problem: str = Field(min_length=1, max_length=2500)
    context: str = Field(default="", max_length=1000)
    constraints: str = Field(default="", max_length=1000)

    @field_validator("problem")
    @classmethod
    def problem_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Describe the problem you want to understand or solve.")
        return value.strip()


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class AnalysisChatRequest(ProfileAnalysisRequest):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)


class CollectionResearchChatRequest(BaseModel):
    problem: str = Field(min_length=1, max_length=2500)
    context: str = Field(default="", max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)

    @field_validator("problem")
    @classmethod
    def research_problem_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Describe the research question you want to explore.")
        return value.strip()


@app.exception_handler(GoogleAPIError)
@app.exception_handler(GoogleGenAIAPIError)
async def google_ai_error_handler(request: Request, error: Exception):
    logger.exception("Google AI provider request failed for %s", request.url.path)
    return JSONResponse(
        status_code=502,
        content={
            "detail": (
                "The AI provider could not complete the request. Check the Google "
                "API key, model configuration, access, and quota; review the "
                "backend terminal for the provider error."
            )
        },
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Autonomous Data Agent is running."}


@app.post("/profile")
def profile_dataset(request: ProfileRequest):
    if any(len(row) != len(request.columns) for row in request.rows):
        raise HTTPException(
            status_code=422,
            detail="Each row must contain one value per column.",
        )
    data = pd.DataFrame(request.rows, columns=request.columns)
    profile = DataProfiler().run_full_profile(data)
    return {"status": "profiled", "profile": profile}


@app.post("/cleaning-recommendations")
def get_cleaning_recommendations(request: ProfileAnalysisRequest):
    result = hygiene_node({"profile": request.profile})
    return {
        "status": "recommendations_ready",
        "cleaning_proposals": result["cleaning_proposals"],
        "cleaning_code": result["cleaning_code"],
    }


@app.post("/reason")
def reason_about_dataset(request: ReasoningRequest):
    return reasoning_node(request.profile, request.objective)


@app.post("/collection-research")
def research_data_collection(request: CollectionResearchRequest):
    return collection_research_node(
        request.problem,
        request.context,
        request.constraints,
    )


@app.post("/collection-research-chat")
def chat_about_data_collection(request: CollectionResearchChatRequest):
    history = [message.model_dump() for message in request.history]
    try:
        return collection_research_chat_node(
            request.problem,
            history,
            request.context,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not validate the research assistant response: {error}",
        ) from error


@app.post("/analysis-chat")
def chat_about_analysis(request: AnalysisChatRequest):
    history = [message.model_dump() for message in request.history]
    return analysis_chat_node(request.profile, request.question, history)


@app.post("/analysis-investigations")
def generate_analysis_investigations(request: ProfileAnalysisRequest):
    return analysis_investigations_node(request.profile)


@app.post("/run")
def run_agent(request: DataRequest):
    thread_id = request.thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    if agent_graph.get_state(config).next:
        raise HTTPException(
            status_code=409,
            detail="A pipeline is already active for this thread.",
        )

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as csv_file:
        dataset_path = csv_file.name

    try:
        pd.DataFrame(request.data).to_csv(dataset_path, index=False)
        state = {"dataset_path": dataset_path, "raw_data": request.data}
        result = agent_graph.invoke(state, config=config)
        checkpoint = agent_graph.get_state(config)
        return {
            "thread_id": thread_id,
            "status": result.get("status"),
            "next": list(checkpoint.next),
            "result": result,
        }
    finally:
        os.unlink(dataset_path)


@app.post("/approve")
def approve_agent(request: ApprovalRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    checkpoint = agent_graph.get_state(config)
    if "executor" not in checkpoint.next:
        raise HTTPException(
            status_code=409,
            detail="Pipeline is not waiting for an approval.",
        )

    agent_graph.update_state(config, {"human_approved": request.approved})
    result = agent_graph.invoke(None, config=config)
    checkpoint = agent_graph.get_state(config)
    return {
        "thread_id": request.thread_id,
        "status": result.get("status"),
        "next": list(checkpoint.next),
        "result": result,
    }
