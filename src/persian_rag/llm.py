"""Pluggable LLM providers for local inference servers and cloud APIs."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .config import RAGConfig


class LLMError(RuntimeError):
    """Raised when an LLM provider fails to produce a completion."""


@dataclass
class LLMResponse:
    """Structured completion result returned by an LLM provider."""

    text: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class LLMProvider(ABC):
    """Abstract interface for chat-completion LLM backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        """Generate an assistant reply from OpenAI-style chat messages."""


class OpenAICompatibleLLM(LLMProvider):
    """HTTP chat-completion client for OpenAI, llama.cpp, vLLM, Ollama, or OpenRouter."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local-no-key",
        *,
        timeout_s: float = 90.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return f"openai-compat:{self.model}"

    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"LLM HTTP {exc.code} from {url}: {body}") from exc
        except Exception as exc:
            raise LLMError(f"LLM request to {url} failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"No choices returned from {url}")
        content = choices[0].get("message", {}).get("content", "")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=str(content).strip(),
            model=str(data.get("model") or self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class ExtractiveFallbackLLM(LLMProvider):
    """Deterministic zero-network responder that summarizes grounded retrieved snippets.

    Ideal for offline smoke tests, CI, and verifying retrieval quality without a GPU
    or paid API key.
    """

    @property
    def name(self) -> str:
        return "extractive-local"

    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        user_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
                break

        lines = [ln.strip() for ln in user_content.splitlines() if ln.strip()]
        passages = [ln for ln in lines if ln.startswith("[") and "]" in ln]
        if not passages:
            return LLMResponse(
                text="اطلاعات کافی در اسناد بازیابی‌شده برای پاسخ به این پرسش یافت نشد.",
                model=self.name,
            )
        summary_lines = ["بر اساس اسناد بازیابی‌شده:"]
        for item in passages[:3]:
            summary_lines.append(f"- {item[:260]}")
        return LLMResponse(text="\n".join(summary_lines), model=self.name)


def build_llm_provider(config: RAGConfig) -> LLMProvider:
    """Factory that builds the configured local or API LLM provider."""
    kind = config.llm_provider.strip().lower()
    if kind in {"extractive", "offline", "mock"}:
        return ExtractiveFallbackLLM()
    if kind in {"openai", "openai_compatible", "api", "llamacpp", "ollama", "vllm", "gemini"}:
        return OpenAICompatibleLLM(
            model=config.llm_model,
            base_url=config.llm_base_url,
            api_key=config.llm_api_key,
            timeout_s=config.request_timeout_s,
        )
    raise ValueError(f"Unknown llm_provider: {config.llm_provider!r}")
