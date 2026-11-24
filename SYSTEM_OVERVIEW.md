# System Overview

## Purpose

Autonomous Data Agent is a Python application for exploring tabular data, reviewing data quality, preparing a cleaned copy, and getting profile-informed guidance. It combines a Streamlit user interface, a FastAPI service, deterministic Pandas/statistical analysis, and optional Google Gemini model calls.

The application is exploratory: analysis signals are not proof of errors or causes, model guidance is advisory, and the modeling page creates a plan rather than training a model.

## Architecture

```text
User's browser
    |
    v
Streamlit UI (frontend/app.py)
    |                         \
    | local Pandas/statistics  \ HTTP requests (AGENT_API_URL)
    v                           v
Frontend analysis modules    FastAPI (backend/main.py)
                                  |             \
                                  |              \ Gemini via LangChain
                                  v               v
                           DataProfiler       AI guidance nodes
                                  |
                                  v
                       Profile and API responses
```

The Streamlit app owns the interactive workflow and keeps uploaded datasets, profiles, choices, and many generated results in `st.session_state`. Some computations run directly in the frontend; profile generation and AI-backed features are requested from the backend. The API can also be run independently.

### Main components

| Component | Responsibility |
|---|---|
| `frontend/app.py` | Streamlit navigation, CSV upload, profiling requests, visual analysis, diagnostics, cleaning controls, and modeling guidance. |
| `frontend/data_preparation.py` | Spreadsheet/file preparation and research/data-collection interface; supports table preparation and inspection of supported image/document archives. |
| `frontend/descriptive_analysis.py` | Builds descriptive summaries from user-selected measures, time periods, and segment dimensions, and renders the results. |
| `frontend/analysis_statistics.py` | Target-association screening and statistical summaries. |
| `frontend/analysis_time_series.py` | Time-based aggregation, trend summaries, and early/late distribution-drift checks. |
| `frontend/causal_analysis.py` | Conditional target/feature relationship mapping; these are exploratory relationships, not causal findings. |
| `frontend/analysis_advanced.py` | Model-readiness screening, multivariate anomaly screening, and cohort comparison. |
| `frontend/analysis_recommendations.py` | Dataset-specific exploratory-analysis recommendations. |
| `frontend/cleaning.py` | Applies explicit user-selected cleaning operations to a copy of the dataset. |
| `frontend/post_analysis_diagnostics.py` | Renders diagnostic support signals alongside AI-generated interpretation. |
| `frontend/business_record_keeper.py` | Business-intake chat, record-plan display, downloadable CSV/printable sheets, and basic checks of collected records. |
| `backend/main.py` | FastAPI application, request validation, REST endpoints, error handling, and LangGraph pipeline control. |
| `backend/tools.py` | `DataProfiler`, which produces the structured profile, plus standalone Python/SQL execution helpers. |
| `backend/nodes.py` | LangGraph nodes and model-backed guidance, chat, diagnostic, research-plan, and narrative functions. |
| `backend/graph.py`, `backend/state.py` | The approval-gated LangGraph and its state schema. |

## User workflows

### 1. Explore an uploaded dataset

1. On **Analysis**, the user uploads a CSV. The UI decodes it into a Pandas DataFrame, shows a preview, and keeps it in the current Streamlit session.
2. On request, the UI posts the column names and all table rows to `POST /profile`. The backend constructs a DataFrame and runs `DataProfiler`.
3. The profile includes dataset metadata, data-quality findings, numeric/categorical/boolean/datetime summaries, semantic inference, and feature-dynamics signals. Numeric summaries include distribution statistics and IQR-based outlier counts; quality screening includes missingness, duplicate rows, constant columns, mixed types, and other deterministic checks.
4. The UI combines that profile with local exploratory views: distributions, relationships, time patterns, target-focused screening, model readiness, anomaly candidates, and cohort comparisons. Available sections depend on the dataset and selected columns.
5. **Post-Analysis Diagnostics** adds profile-based screening signals and can request AI interpretation and follow-up checks. **Descriptive Analysis** summarizes selected measures over time and segments and can request an AI-written narrative from those aggregates.

### 2. Clean a dataset

The Cleaning page presents profile findings and lets the user explicitly choose operations such as trimming whitespace, replacing infinite numeric values, removing fully empty rows/columns, removing exact duplicates, or handling missing values. These actions produce a separate DataFrame copy with a summary and CSV download; the uploaded dataset remains unchanged. Optional AI cleaning recommendations return explanatory text and suggested Pandas code, but the UI does not execute that code.

### 3. Get analysis or modeling guidance

The UI can send a dataset profile and a user question/objective to the backend for analysis chat, investigation prompts, cleaning guidance, or a modeling plan. The modeling response is intended to recommend preparation, baselines, validation, metrics, and risks; it does not train or evaluate a model.

### 4. Research and record collection

The Research and Data Collection page supports preparation of existing tabular files and a business-record-keeper flow. The business chat builds a validated starter plan, including daily fields and optional event-based trackers. The UI can create example/blank CSVs and a printable sheet, then check uploaded daily records for missing or unexpected fields, invalid dates/numbers, repeated dates, and other basic issues. These checks do not establish that records are accurate.

## Backend API

All application endpoints are defined in `backend/main.py`. FastAPI's interactive schema is available at `/docs` when the service is running.

| Method and path | Purpose |
|---|---|
| `GET /health` | Basic service health response. |
| `POST /profile` | Profile a table supplied as `columns` and `rows`. |
| `POST /cleaning-recommendations` | Ask the model for cleaning observations and suggested code from a profile. |
| `POST /reason` | Return profile-informed analysis/modeling guidance for an objective. |
| `POST /analysis-chat` | Answer a question using a profile, optional business context, and bounded chat history. |
| `POST /analysis-investigations` | Generate up to six profile-grounded investigation ideas. |
| `POST /post-analysis-diagnostics` | Generate a structured diagnostic report from a profile and optional business context. |
| `POST /descriptive-narrative` | Narrate a precomputed aggregate summary and optional business context. |
| `POST /business-research-chat` | Continue or finalize a business-record planning conversation; validates a finalized plan. |
| `POST /run` | Start the LangGraph profiling-and-cleaning-recommendation pipeline for supplied rows. |
| `POST /approve` | Resume a pipeline thread with an approval or rejection decision. |

Request models enforce required fields and size limits for chat messages, histories, questions, and objectives. Provider failures are logged server-side and returned as `502`; malformed requests are rejected by FastAPI/Pydantic, and invalid pipeline or plan states return conflict/validation errors.

## Approval pipeline

`backend/graph.py` defines a linear LangGraph:

```text
profiler -> hygiene -> [pause before executor] -> executor -> END
```

`POST /run` creates a thread ID if none is supplied, writes the submitted rows to a temporary CSV, profiles the file, and asks Gemini for cleaning recommendations. The graph uses a process-memory `MemorySaver` checkpoint and pauses before `executor`. `POST /approve` can resume a paused thread with `approved: true` or `false`.

**Current implementation limit:** the executor is a stub. A rejection returns `rejected`; approval returns `cleaned`, but does not apply the proposed code or modify a dataset. The generated code is not executed by this pipeline. Checkpoints are held in process memory, so they are not durable across backend restarts or shared across multiple backend workers. The Streamlit cleaning workflow is separate and applies only explicit user-selected operations locally to a copy.

## Data handling and AI boundaries

- CSV uploads are held in Streamlit session state for interactive use. Profiling sends the full table to the configured backend API; profiling itself is deterministic and does not require a model call.
- AI features receive a structured profile or, for descriptive narratives, precomputed aggregates—not the UI's raw row set. The profile may contain category examples, column names, or other values derived from the data.
- The UI heuristically marks some columns as sensitive and lets the user review those selections. For model-backed profile requests it removes profile details associated with the selected sensitive columns. This is a minimization aid, not a guarantee of anonymization or automatic detection of all sensitive information. The original upload and local analysis are not changed by this filtering.
- Model-backed endpoints require valid Google GenAI credentials in the backend environment. Provider selection starts with `GOOGLE_GENAI_MODEL` and tries configured fallback model names when a model is not found.
- Business context and conversation messages are sent to the backend when using the corresponding AI features. Avoid including personal or confidential information unless authorized.

## Configuration and running locally

The backend loads a project-root `.env` file. Relevant configuration read directly by the application includes:

| Variable | Use |
|---|---|
| `AGENT_API_URL` | Backend base URL used by the Streamlit app; defaults to `http://localhost:8000`. |
| `GOOGLE_GENAI_MODEL` | Preferred Gemini model; defaults to `gemini-3.8-flash`, with fallback candidates in `backend/nodes.py`. |
| Google GenAI credentials | Must be available to the Google GenAI client in the backend environment. |

Install both service dependency sets from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m pip install -r frontend\requirements.txt
```

Run the API and UI in separate terminals:

```powershell
python -m uvicorn main:app --app-dir backend --reload
```

```powershell
streamlit run frontend\app.py
```

The UI defaults to the API at `http://localhost:8000`; set `AGENT_API_URL` if the backend is elsewhere. The optional `docker-compose.yml` declares MySQL 8 and ChromaDB services with persistent volumes and MySQL environment variables. The current Python application code does not reference those services, so they are not required for the described UI/API workflows.

## Dependencies and verification

Backend and frontend dependencies are listed separately in `backend/requirements.txt` and `frontend/requirements.txt`. The project contains focused tests alongside selected backend/frontend modules. The active application paths are the Streamlit UI and FastAPI backend; Docker services are infrastructure declarations, not currently wired into those paths.

## Current scope and limitations

- The profiler reports screening signals and heuristics; business-specific correctness requires user-defined rules and review.
- Statistical associations, anomaly flags, drift checks, and descriptive comparisons do not establish causation.
- The app does not train models or produce predictions.
- The approval-gated graph currently does not perform cleaning, and its in-memory checkpoint is not a durable job store.
- The MySQL and ChromaDB containers are declared but are not used by the current application code.
