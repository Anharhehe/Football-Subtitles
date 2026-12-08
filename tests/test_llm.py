import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from fbsubs.server.llm import (
    AnthropicClient,
    GroqClient,
    LLMUnavailable,
    NullClient,
    OllamaClient,
    get_llm,
)


class FakeGroqAPIError(Exception):
    pass


class FakeGroqAPITimeoutError(FakeGroqAPIError):
    pass


class FakeGroqAPIConnectionError(FakeGroqAPIError):
    pass


class FakeGroqAPIStatusError(FakeGroqAPIError):
    pass


def test_get_llm_defaults_to_null_and_requires_anthropic_key(monkeypatch):
    monkeypatch.delenv("FBSUBS_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(get_llm(), NullClient)

    monkeypatch.setenv("FBSUBS_LLM_PROVIDER", "anthropic")
    assert isinstance(get_llm(), NullClient)
    with pytest.raises(LLMUnavailable, match="API key"):
        get_llm().complete("system", "question")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert isinstance(get_llm(), AnthropicClient)


def test_get_llm_selects_supported_provider_and_rejects_unknown(monkeypatch):
    monkeypatch.setenv("FBSUBS_LLM_PROVIDER", "ollama")
    assert isinstance(get_llm(), OllamaClient)
    monkeypatch.setenv("FBSUBS_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    assert isinstance(get_llm(), GroqClient)
    assert get_llm().model == "openai/gpt-oss-120b"
    monkeypatch.setenv("FBSUBS_LLM_PROVIDER", "other")
    with pytest.raises(ValueError, match="Unsupported"):
        get_llm()


def _install_fake_groq(monkeypatch, response=None, error=None):
    calls = []
    api_keys = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if error is not None:
                raise error
            return response or SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    class FakeGroq:
        def __init__(self, api_key):
            api_keys.append(api_key)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    module = ModuleType("groq")
    module.Groq = FakeGroq
    module.APIError = FakeGroqAPIError
    module.APITimeoutError = FakeGroqAPITimeoutError
    module.APIConnectionError = FakeGroqAPIConnectionError
    module.APIStatusError = FakeGroqAPIStatusError
    monkeypatch.setitem(sys.modules, "groq", module)
    return calls, api_keys


def test_groq_client_forwards_system_and_user_prompts_deterministically(monkeypatch):
    calls, api_keys = _install_fake_groq(monkeypatch)
    client = GroqClient(api_key="test-key", model="test-model")
    user_prompt = "Retrieved transcript: [#12 | 00:30-00:35] EN: Salah scores!"

    assert client.complete("system rules", user_prompt, timeout=7) == "answer"
    assert api_keys == ["test-key"]
    assert calls == [{
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "system rules"},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "seed": 0,
        "max_completion_tokens": 300,
        "timeout": 7,
    }]


def test_groq_missing_key_is_unavailable_without_loading_sdk(monkeypatch):
    monkeypatch.setenv("FBSUBS_LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def fail_if_sdk_imported(_name):
        pytest.fail("Groq SDK should not be imported without an API key")

    monkeypatch.setattr("fbsubs.server.llm.importlib.import_module", fail_if_sdk_imported)
    client = get_llm()
    assert isinstance(client, NullClient)
    with pytest.raises(LLMUnavailable, match="Groq API key"):
        client.complete("system", "user")
    with pytest.raises(LLMUnavailable, match="Groq API key"):
        GroqClient(api_key="").complete("system", "user")


@pytest.mark.parametrize(
    ("exception_type", "message"),
    [
        (FakeGroqAPITimeoutError, "Groq request timed out"),
        (FakeGroqAPIConnectionError, "Could not connect to Groq"),
        (FakeGroqAPIStatusError, "Groq rejected the completion request"),
        (FakeGroqAPIError, "Groq request failed"),
    ],
)
def test_groq_api_errors_are_sanitized(monkeypatch, exception_type, message):
    _install_fake_groq(
        monkeypatch,
        error=exception_type("authorization detail includes test-key"),
    )
    client = GroqClient(api_key="test-key")

    with pytest.raises(LLMUnavailable, match=message) as error:
        client.complete("system", "user")
    assert "test-key" not in str(error.value)


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (SimpleNamespace(choices=[]), "invalid response"),
        (
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  "))]),
            "empty response",
        ),
    ],
)
def test_groq_empty_response_is_unavailable(monkeypatch, response, message):
    _install_fake_groq(monkeypatch, response=response)
    with pytest.raises(LLMUnavailable, match=message):
        GroqClient(api_key="test-key").complete("system", "user")


def test_ollama_client_posts_chat_and_returns_content(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self):
            return b'{"message":{"content":"{\\"found\\":false}"}}'

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr("fbsubs.server.llm.urlopen", fake_urlopen)
    result = OllamaClient(model="test-model", url="http://localhost:11434/").complete(
        "system prompt", "user prompt", timeout=7
    )

    request, timeout = requests[0]
    body = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "http://localhost:11434/api/chat"
    assert timeout == 7
    assert body["model"] == "test-model"
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert body["stream"] is False
    assert result == '{"found":false}'


def test_ollama_network_failures_are_converted(monkeypatch):
    def fail_urlopen(request, timeout):
        raise TimeoutError("simulated network timeout")

    monkeypatch.setattr("fbsubs.server.llm.urlopen", fail_urlopen)
    with pytest.raises(LLMUnavailable, match="Ollama request failed"):
        OllamaClient().complete("system", "user", timeout=0.1)


def test_anthropic_client_uses_deterministic_completion(monkeypatch):
    calls = []

    class FakeAnthropic:
        def __init__(self, api_key):
            assert api_key == "test-secret"
            self.messages = self

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="answer")])

    module = ModuleType("anthropic")
    module.Anthropic = FakeAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    client = AnthropicClient(api_key="test-secret", model="test-model")

    assert client.complete("system", "user", timeout=4) == "answer"
    assert calls[0]["model"] == "test-model"
    assert calls[0]["temperature"] == 0
    assert calls[0]["max_tokens"] == 300
    assert calls[0]["timeout"] == 4
