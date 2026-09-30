from types import SimpleNamespace

import nodes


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

    state = {"eda_report": {"total_rows": 1, "columns": ["col1"]}}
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

    state = {"eda_report": {"total_rows": 1, "columns": ["col1"]}}
    result = nodes.hygiene_node(state)

    assert captured == ["gemini-1.5-pro", "gemini-3.8-flash"]
    assert result["cleaning_code"].strip() == "print('fallback')"
