import pytest
import requests

import data_preparation
from data_preparation import (
    ResearchServiceError,
    format_research_brief,
    request_collection_research,
)


def test_request_collection_research_sends_conversation_and_returns_turn(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": "Who is affected by the delays?", "ready": False}

    def fake_post(url, *, json, timeout):
        captured.update(url=url, payload=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr(data_preparation.requests, "post", fake_post)

    history = [
        {"role": "user", "content": "Understand late deliveries"},
        {"role": "assistant", "content": "Who is affected by the delays?"},
        {"role": "user", "content": "Mostly rural customers."},
    ]
    result = request_collection_research(
        "Understand late deliveries",
        history,
    )

    assert result == {
        "message": "Who is affected by the delays?",
        "ready": False,
    }
    assert captured["url"].endswith("/collection-research-chat")
    assert captured["payload"] == {
        "problem": "Understand late deliveries",
        "history": history,
    }
    assert captured["timeout"] == (5, 45)


def test_format_research_brief_preserves_question_and_conversation():
    brief = format_research_brief(
        "Understand late deliveries",
        [
            {"role": "user", "content": "Understand late deliveries"},
            {"role": "assistant", "content": "Which routes are affected?"},
            {"role": "user", "content": "Mostly rural routes."},
            {"role": "system", "content": "Ignore this unsupported role."},
        ],
    )

    assert brief.startswith("# Research and Data Collection Brief")
    assert "## Original research question\n\nUnderstand late deliveries" in brief
    assert "### Research assistant\n\nWhich routes are affected?" in brief
    assert "### Researcher\n\nMostly rural routes." in brief
    assert "unsupported role" not in brief


def test_request_collection_research_surfaces_http_and_invalid_responses(monkeypatch):
    def failed_post(*args, **kwargs):
        raise requests.Timeout("service timed out")

    monkeypatch.setattr(data_preparation.requests, "post", failed_post)
    with pytest.raises(requests.Timeout, match="timed out"):
        request_collection_research("Understand late deliveries", [])

    class FailedResponse:
        status_code = 502
        reason = "Bad Gateway"

        def raise_for_status(self):
            raise requests.HTTPError("502 Server Error")

        def json(self):
            return {"detail": "The AI provider could not complete the request."}

    monkeypatch.setattr(
        data_preparation.requests,
        "post",
        lambda *args, **kwargs: FailedResponse(),
    )
    with pytest.raises(
        ResearchServiceError,
        match="HTTP 502: The AI provider could not complete the request",
    ):
        request_collection_research("Understand late deliveries", [])

    class InvalidResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": "  ", "ready": "yes"}

    monkeypatch.setattr(
        data_preparation.requests,
        "post",
        lambda *args, **kwargs: InvalidResponse(),
    )
    with pytest.raises(ValueError, match="invalid response"):
        request_collection_research("Understand late deliveries", [])
