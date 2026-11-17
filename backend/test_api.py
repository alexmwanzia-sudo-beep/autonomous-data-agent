

from types import SimpleNamespace

from fastapi.testclient import TestClient

import main


class FakeGraph:
    def __init__(self):
        self.next = ()
        self.approval = None

    def invoke(self, state, config):
        if state is None:
            self.next = ()
            status = "cleaned" if self.approval else "rejected"
        else:
            self.next = ("executor",)
            status = "awaiting_approval"
        return {"status": status}

    def get_state(self, config):
        return SimpleNamespace(next=self.next)

    def update_state(self, config, state):
        self.approval = state["human_approved"]


def test_run_starts_pipeline_and_returns_approval_checkpoint(monkeypatch):
    graph = FakeGraph()
    monkeypatch.setattr(main, "agent_graph", graph)
    client = TestClient(main.app)

    response = client.post("/run", json={"data": [{"value": 3}]})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_approval"
    assert body["next"] == ["executor"]
    assert body["thread_id"]


def test_approve_resumes_pipeline(monkeypatch):
    graph = FakeGraph()
    graph.next = ("executor",)
    monkeypatch.setattr(main, "agent_graph", graph)
    client = TestClient(main.app)

    response = client.post(
        "/approve",
        json={"thread_id": "pipeline-1", "approved": True},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "cleaned"
    assert response.json()["next"] == []


def test_approve_rejects_pipeline_not_waiting_for_approval(monkeypatch):
    graph = FakeGraph()
    monkeypatch.setattr(main, "agent_graph", graph)
    client = TestClient(main.app)

    response = client.post(
        "/approve",
        json={"thread_id": "unknown-pipeline", "approved": True},
    )

    assert response.status_code == 409


def test_run_rejects_an_active_thread(monkeypatch):
    graph = FakeGraph()
    graph.next = ("executor",)
    monkeypatch.setattr(main, "agent_graph", graph)
    client = TestClient(main.app)

    response = client.post(
        "/run",
        json={"thread_id": "pipeline-1", "data": [{"value": 3}]},
    )

    assert response.status_code == 409


def test_profile_endpoint_returns_a_profile():
    client = TestClient(main.app)

    response = client.post(
        "/profile",
        json={
            "columns": ["value"],
            "rows": [[1], [2], [3]],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "profiled"
    assert body["profile"]["metadata"]["row_count"] == 3
    assert body["profile"]["numeric_stats"]["value"]["mean"] == 2.0


def test_profile_endpoint_rejects_rows_with_wrong_width():
    client = TestClient(main.app)

    response = client.post(
        "/profile",
        json={"columns": ["first", "second"], "rows": [[1]]},
    )

    assert response.status_code == 422


def test_cleaning_recommendations_endpoint_uses_profile(monkeypatch):
    monkeypatch.setattr(
        main,
        "hygiene_node",
        lambda state: {
            "status": "awaiting_approval",
            "cleaning_proposals": "Handle missing values.",
            "cleaning_code": "df = df.dropna()",
        },
    )
    client = TestClient(main.app)

    response = client.post(
        "/cleaning-recommendations",
        json={"profile": {"metadata": {"row_count": 3}}},
    )

    assert response.status_code == 200
    assert response.json()["cleaning_proposals"] == "Handle missing values."


def test_reason_endpoint_uses_goal_and_profile(monkeypatch):
    monkeypatch.setattr(
        main,
        "reasoning_node",
        lambda profile, objective: {
            "status": "complete",
            "reasoning": f"Plan for {objective}: {profile['metadata']['row_count']} rows",
        },
    )
    client = TestClient(main.app)

    response = client.post(
        "/reason",
        json={
            "profile": {"metadata": {"row_count": 3}},
            "objective": "Predict sales",
        },
    )

    assert response.status_code == 200
    assert response.json()["reasoning"] == "Plan for Predict sales: 3 rows"


def test_collection_research_endpoint_uses_problem_and_context(monkeypatch):
    captured = {}

    def fake_collection_research(problem, context, constraints):
        captured.update(
            problem=problem,
            context=context,
            constraints=constraints,
        )
        return {"status": "complete", "research_plan": "Start with a pilot survey."}

    monkeypatch.setattr(main, "collection_research_node", fake_collection_research)
    client = TestClient(main.app)

    response = client.post(
        "/collection-research",
        json={
            "problem": "Customers are leaving.",
            "context": "A small online shop.",
            "constraints": "Two weeks.",
        },
    )

    assert response.status_code == 200
    assert response.json()["research_plan"] == "Start with a pilot survey."
    assert captured == {
        "problem": "Customers are leaving.",
        "context": "A small online shop.",
        "constraints": "Two weeks.",
    }


def test_collection_research_endpoint_rejects_empty_problem():
    client = TestClient(main.app)

    response = client.post("/collection-research", json={"problem": " "})

    assert response.status_code == 422


def test_collection_research_chat_endpoint_passes_history(monkeypatch):
    captured = {}

    def fake_collection_research_chat(problem, history, context):
        captured.update(problem=problem, history=history, context=context)
        return {
            "status": "complete",
            "message": "What would count as a late delivery?",
            "ready": False,
        }

    monkeypatch.setattr(
        main,
        "collection_research_chat_node",
        fake_collection_research_chat,
    )
    client = TestClient(main.app)
    history = [
        {"role": "user", "content": "Why are deliveries late?"},
        {"role": "assistant", "content": "Who is affected?"},
        {"role": "user", "content": "Customers in rural areas."},
    ]

    response = client.post(
        "/collection-research-chat",
        json={
            "problem": "Why are deliveries late?",
            "history": history,
            "context": "Retail; daily dispatch logs are available.",
        },
    )

    assert response.status_code == 200
    assert response.json()["ready"] is False
    assert captured == {
        "problem": "Why are deliveries late?",
        "history": history,
        "context": "Retail; daily dispatch logs are available.",
    }


def test_collection_research_chat_endpoint_rejects_blank_problem():
    response = TestClient(main.app).post(
        "/collection-research-chat",
        json={"problem": " "},
    )

    assert response.status_code == 422


def test_analysis_chat_uses_profile_question_and_conversation(monkeypatch):
    captured = {}

    def fake_analysis_chat(profile, question, history):
        captured["profile"] = profile
        captured["question"] = question
        captured["history"] = history
        return {"status": "complete", "answer": "The profile shows 3 rows."}

    monkeypatch.setattr(main, "analysis_chat_node", fake_analysis_chat)
    client = TestClient(main.app)

    response = client.post(
        "/analysis-chat",
        json={
            "profile": {"metadata": {"row_count": 3}},
            "question": "How many rows are there?",
            "history": [
                {"role": "user", "content": "Explain the profile."},
                {"role": "assistant", "content": "It summarizes the dataset."},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "The profile shows 3 rows."
    assert captured["question"] == "How many rows are there?"
    assert captured["history"][0]["role"] == "user"
    assert captured["profile"]["metadata"]["row_count"] == 3


def test_analysis_chat_rejects_oversized_history():
    client = TestClient(main.app)

    response = client.post(
        "/analysis-chat",
        json={
            "profile": {"metadata": {"row_count": 3}},
            "question": "Explain this profile.",
            "history": [
                {"role": "user", "content": f"Question {index}"}
                for index in range(13)
            ],
        },
    )

    assert response.status_code == 422


def test_analysis_investigations_endpoint_uses_supplied_profile(monkeypatch):
    captured = {}

    def fake_investigations(profile):
        captured["profile"] = profile
        return {
            "status": "complete",
            "investigations": [{
                "priority": "High",
                "title": "Check missing values",
                "signal": "column_x is missing in 40% of rows",
                "why_it_matters": "This may bias downstream analysis.",
                "question": "Why are values missing in column_x?",
                "suggested_checks": ["Compare missingness by date."],
            }],
        }

    monkeypatch.setattr(main, "analysis_investigations_node", fake_investigations)
    client = TestClient(main.app)

    response = client.post(
        "/analysis-investigations",
        json={"profile": {"metadata": {"row_count": 100}}},
    )

    assert response.status_code == 200
    assert response.json()["investigations"][0]["priority"] == "High"
    assert captured["profile"]["metadata"]["row_count"] == 100
