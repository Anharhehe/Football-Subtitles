import importlib
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..config import LLM_TIMEOUT_S


class LLMUnavailable(RuntimeError):
    """Raised when an LLM cannot provide a completion."""


class LLMClient:
    provider = "unknown"
    available = True

    def complete(self, system: str, user: str, timeout: float = LLM_TIMEOUT_S) -> str:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self._api_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model or os.getenv("FBSUBS_LLM_MODEL", "claude-haiku-5-5")
        self.available = bool(self._api_key)

    def complete(self, system: str, user: str, timeout: float = LLM_TIMEOUT_S) -> str:
        if not self._api_key:
            raise LLMUnavailable("Anthropic API key is not configured.")
        try:
            anthropic = importlib.import_module("anthropic")
        except ImportError as error:
            raise LLMUnavailable("The Anthropic client package is not installed.") from error

        try:
            client = anthropic.Anthropic(api_key=self._api_key)
            response = client.messages.create(
                model=self.model,
                max_tokens=300,
                temperature=0,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
        except Exception as error:
            raise LLMUnavailable("Anthropic request failed.") from error

        try:
            text = "".join(block.text for block in response.content if hasattr(block, "text"))
        except (AttributeError, TypeError) as error:
            raise LLMUnavailable("Anthropic returned an invalid response.") from error
        if not text:
            raise LLMUnavailable("Anthropic returned an empty response.")
        return text


class GroqClient(LLMClient):
    provider = "groq"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        configured_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        self._api_key = configured_key.strip()
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.available = bool(self._api_key)

    def complete(self, system: str, user: str, timeout: float = LLM_TIMEOUT_S) -> str:
        if not self._api_key:
            raise LLMUnavailable("Groq API key is not configured.")
        try:
            groq = importlib.import_module("groq")
        except ImportError:
            raise LLMUnavailable("The Groq client package is not installed.") from None

        try:
            client = groq.Groq(api_key=self._api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                seed=0,
                max_completion_tokens=300,
                timeout=timeout,
            )
        except groq.APITimeoutError:
            raise LLMUnavailable("Groq request timed out.") from None
        except groq.APIConnectionError:
            raise LLMUnavailable("Could not connect to Groq.") from None
        except groq.APIStatusError:
            raise LLMUnavailable("Groq rejected the completion request.") from None
        except groq.APIError:
            raise LLMUnavailable("Groq request failed.") from None

        try:
            text = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError):
            raise LLMUnavailable("Groq returned an invalid response.") from None
        if not isinstance(text, str) or not text.strip():
            raise LLMUnavailable("Groq returned an empty response.")
        return text


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self, model: str | None = None, url: str | None = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")

    def complete(self, system: str, user: str, timeout: float = LLM_TIMEOUT_S) -> str:
        request_body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0},
        }).encode("utf-8")
        request = Request(
            self.url + "/api/chat",
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            text = payload["message"]["content"]
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError) as error:
            raise LLMUnavailable("Ollama request failed or returned an invalid response.") from error
        if not isinstance(text, str) or not text:
            raise LLMUnavailable("Ollama returned an empty response.")
        return text


class NullClient(LLMClient):
    provider = "none"
    available = False

    def __init__(self, reason: str = "No LLM provider is configured."):
        self.reason = reason

    def complete(self, system: str, user: str, timeout: float = LLM_TIMEOUT_S) -> str:
        raise LLMUnavailable(self.reason)


def get_llm() -> LLMClient:
    provider = os.getenv("FBSUBS_LLM_PROVIDER", "none").strip().lower()
    if provider in ("", "none"):
        return NullClient()
    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            return NullClient("Anthropic API key is not configured.")
        return AnthropicClient()
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY", "").strip():
            return NullClient("Groq API key is not configured.")
        return GroqClient()
    if provider == "ollama":
        return OllamaClient()
    raise ValueError(f"Unsupported LLM provider: {provider}")
