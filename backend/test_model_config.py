from types import SimpleNamespace

import nodes
import pytest


class FakeModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.content = "EXPLANATION:\nLooks fine.\nPYTHON_CODE:\n```python\nprint('hello')\n```"

    def invoke(self, prompt):
        return self


def test_hygiene_uses_supported_gemini_model(monkeypatch):
    captured = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            captured.append(self.model)
            self.content = "EXPLANATION:\nLooks fine.\nPYTHON_CODE:\n```python\nprint('hello')\n```"

        def invoke(self, prompt):
            return self

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    state = {"profile": {"metadata": {"row_count": 1, "dtypes": {"col1": "int64"}}}}
    result = nodes.hygiene_node(state)

    assert captured[0] == "gemini-3.8-flash"
    assert result["cleaning_code"].strip() == "print('hello')"


def test_hygiene_falls_back_when_model_not_found(monkeypatch):
    captured = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            captured.append(self.model)
            if self.model == "gemini-1.5-pro":
                raise nodes.google_exceptions.NotFound("bad model")
            self.content = "EXPLANATION:\nLooks fine.\nPYTHON_CODE:\n```python\nprint('fallback')\n```"

        def invoke(self, prompt):
            return self

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    monkeypatch.setenv("GOOGLE_GENAI_MODEL", "gemini-1.5-pro")

    state = {"profile": {"metadata": {"row_count": 1, "dtypes": {"col1": "int64"}}}}
    result = nodes.hygiene_node(state)

    assert captured == ["gemini-1.5-pro", "gemini-3.8-flash"]
    assert result["cleaning_code"].strip() == "print('fallback')"


def test_collection_research_uses_problem_and_returns_guidance(monkeypatch):
    captured = {}
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            captured["model"] = kwargs["model"]

        def invoke(self, prompt):
            captured["prompt"] = prompt
            return SimpleNamespace(content="A preliminary research plan.")

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    result = nodes.collection_research_node(
        "Customers are leaving.",
        "A small online shop.",
        "Two weeks.",
    )

    assert result == {
        "research_plan": "A preliminary research plan.",
        "status": "complete",
    }
    assert "Customers are leaving." in captured["prompt"]
    assert "A small online shop." in captured["prompt"]
    assert "Two weeks." in captured["prompt"]
    assert "Do not claim to have searched the web" in captured["prompt"]


def test_collection_research_falls_back_for_genai_model_not_found(monkeypatch):
    captured = []
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            captured.append(self.model)

        def invoke(self, prompt):
            if self.model == "gemini-3.8-flash":
                raise nodes.GoogleGenAIClientError(
                    code=404,
                    response_json={"message": "Model not found"},
                )
            return SimpleNamespace(content="Fallback research plan.")

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    result = nodes.collection_research_node("A problem to investigate.")

    assert captured == ["gemini-3.8-flash", "gemini-2.5-flash"]
    assert result["research_plan"] == "Fallback research plan."


def test_collection_research_chat_uses_history_and_returns_next_question(monkeypatch):
    captured = {}
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            captured["model"] = kwargs["model"]
            captured["timeout"] = kwargs["timeout"]
            captured["max_retries"] = kwargs["max_retries"]

        def invoke(self, prompt):
            captured["prompt"] = prompt
            return SimpleNamespace(
                content='{"message":"What would count as a late delivery?","ready":false}'
            )

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)
    history = [
        {"role": "user", "content": "Why are deliveries late?"},
        {"role": "assistant", "content": "Who is affected?"},
        {"role": "user", "content": "Customers in rural areas."},
    ]

    result = nodes.collection_research_chat_node(
        "Why are deliveries late?",
        history,
        '{"business_context":{"industry_or_domain":"Retail"},"sources":["dispatch logs"]}',
    )

    assert result == {
        "message": "What would count as a late delivery?",
        "ready": False,
        "status": "complete",
    }
    assert captured["timeout"] == 30
    assert captured["max_retries"] == 0
    assert "Customers in rural areas." in captured["prompt"]
    assert "Do not assume the needed evidence must be rows and columns" in captured["prompt"]
    assert '"industry_or_domain":"Retail"' in captured["prompt"]
    assert "prioritized source-discovery shortlist" in captured["prompt"]
    assert "not searched or confirmed sources" in captured["prompt"]


def test_collection_research_chat_rejects_malformed_model_response(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            return SimpleNamespace(content="I need to ask a question.")

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    with pytest.raises(ValueError, match="JSON"):
        nodes.collection_research_chat_node("What data do I need?", [])


def test_research_uses_groq_for_plan_and_chat_when_key_is_configured(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    requests = []
    contents = iter(
        [
            "A preliminary research plan.",
            '{"message":"What timeframe matters?","ready":false}',
        ]
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": next(contents)}}]}

    def fake_post(url, **kwargs):
        requests.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(nodes.httpx, "post", fake_post)
    monkeypatch.setattr(
        nodes,
        "_invoke_gemini",
        lambda prompt: pytest.fail("Research unexpectedly called Gemini"),
    )

    plan = nodes.collection_research_node("Why are deliveries late?")
    chat = nodes.collection_research_chat_node("Why are deliveries late?", [])

    assert plan["research_plan"] == "A preliminary research plan."
    assert chat["message"] == "What timeframe matters?"
    assert all(
        url == "https://api.groq.com/openai/v1/chat/completions"
        and kwargs["headers"]["Authorization"] == "Bearer test-key"
        and kwargs["json"]["model"] == "test-model"
        and kwargs["timeout"] == 30
        for url, kwargs in requests
    )


def test_analysis_chat_falls_back_for_genai_model_not_found(monkeypatch):
    captured = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            captured.append(self.model)

        def invoke(self, prompt):
            if self.model == "gemini-3.8-flash":
                raise nodes.GoogleGenAIClientError(
                    code=404,
                    response_json={"message": "Model not found"},
                )
            return SimpleNamespace(content="The profile shows two records.")

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    result = nodes.analysis_chat_node(
        {"metadata": {"row_count": 2}},
        "How many records?",
        [],
    )

    assert captured == ["gemini-3.8-flash", "gemini-2.5-flash"]
    assert result["answer"] == "The profile shows two records."


def test_analysis_investigations_falls_back_for_genai_model_not_found(monkeypatch):
    captured = []
    response = (
        '{"investigations":[{"priority":"High","title":"Review coverage",'
        '"signal":"Two records are present","why_it_matters":"Small samples may '
        'be incomplete","question":"Are all records included?",'
        '"suggested_checks":["Compare against the source"]}]}'
    )

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            captured.append(self.model)

        def invoke(self, prompt):
            if self.model == "gemini-3.8-flash":
                raise nodes.GoogleGenAIClientError(
                    code=404,
                    response_json={"message": "Model not found"},
                )
            return SimpleNamespace(content=response)

    monkeypatch.setattr(nodes, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    result = nodes.analysis_investigations_node({"metadata": {"row_count": 2}})

    assert captured == ["gemini-3.8-flash", "gemini-2.5-flash"]
    assert result["investigations"][0]["title"] == "Review coverage"
