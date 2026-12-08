import pytest

from src.utils.llm_client import GeminiLLMClient


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, params=None, json=None, timeout=None):
        self.calls.append({"url": url, "params": params, "json": json})
        return self.responses.pop(0)


def ok(text, thought=None):
    parts = ([{"text": thought, "thought": True}] if thought else []) + [{"text": text}]
    return FakeResponse(200, {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]})


def client(session, **kw):
    return GeminiLLMClient(api_key="k", model="gemini-test", session=session, sleep=lambda s: None, **kw)


def test_returns_answer_text_and_skips_thought_parts():
    session = FakeSession([ok("final answer", thought="hidden reasoning")])
    assert client(session).complete("q", max_tokens=100, temperature=0.0) == "final answer"
    call = session.calls[0]
    assert call["url"].endswith("/gemini-test:generateContent")
    assert call["json"]["generationConfig"]["maxOutputTokens"] == 100 + 8192
    assert "responseMimeType" not in call["json"]["generationConfig"]


def test_json_schema_requests_json_output():
    session = FakeSession([ok('{"verdict": "AGREEMENT"}')])
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    client(session).complete("q", max_tokens=50, temperature=0.0, json_schema=schema)
    config = session.calls[0]["json"]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == schema


def test_retries_rate_limits_then_succeeds():
    session = FakeSession([FakeResponse(429), FakeResponse(503), ok("done")])
    assert client(session).complete("q", max_tokens=10, temperature=0.0) == "done"
    assert len(session.calls) == 3


def test_gives_up_after_max_retries():
    session = FakeSession([FakeResponse(429)] * 2)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        client(session, max_retries=2).complete("q", max_tokens=10, temperature=0.0)


def test_client_errors_are_not_retried():
    session = FakeSession([FakeResponse(400, text="bad request")])
    with pytest.raises(RuntimeError, match="HTTP 400"):
        client(session).complete("q", max_tokens=10, temperature=0.0)
    assert len(session.calls) == 1


def test_missing_key_is_rejected():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key="replace_me", model="gemini-test")
