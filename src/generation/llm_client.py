"""Gemini API LLM client (OpenAI-compatible) with fast fallback and cooldowns."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

COOLDOWN_SECONDS = 60.0


@dataclass
class LLMResponse:
    """Structured response returned by GeminiClient."""

    content: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class GeminiClient:
    """OpenAI-compatible client for Google Gemini API with automatic fallback models."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: OpenAI | None = None
        self._active_model: str | None = None
        self._cooldown_until: dict[str, float] = {}

        if self.settings.gemini_api_key:
            self._client = OpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.gemini_api_key,
                timeout=self.settings.llm_timeout_seconds,
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _candidate_models(self) -> list[str]:
        """Order models: last working model first, healthy models next, cooled-down last."""
        base = self.settings.ordered_models()
        now = time.monotonic()

        if self._active_model and self._active_model in base:
            base = [self._active_model] + [m for m in base if m != self._active_model]

        healthy: list[str] = []
        cooling: list[str] = []
        for model in base:
            if self._cooldown_until.get(model, 0.0) > now:
                cooling.append(model)
            else:
                healthy.append(model)
        return healthy + cooling

    def _request_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        disable_thinking: bool,
    ):
        assert self._client is not None
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Disable hidden thinking on Gemini 2.5 models for fast, deterministic RAG turns
        if disable_thinking and "2.5" in model:
            kwargs["reasoning_effort"] = "none"
        return self._client.chat.completions.create(**kwargs)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 900,
    ) -> LLMResponse:
        """Send a chat completion request across ordered Gemini fallback models."""
        if not self._client:
            raise RuntimeError(
                "GEMINI_API_KEY chưa được cấu hình. Lấy key miễn phí tại "
                "https://aistudio.google.com/apikey và điền vào file .env."
            )

        models = self._candidate_models()
        last_error: Exception | None = None

        for model in models:
            start = time.perf_counter()
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                completion = self._request_once(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    disable_thinking=True,
                )
            except APIStatusError as exc:
                last_error = exc
                if exc.status_code == 400:
                    # Retry cleanly without reasoning_effort if a model does not support it
                    try:
                        completion = self._request_once(
                            model=model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            disable_thinking=False,
                        )
                    except Exception as inner_exc:
                        last_error = inner_exc
                        self._cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                        logger.warning("Gemini model %s failed on 400 retry: %s", model, inner_exc)
                        continue
                else:
                    self._cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                    logger.warning(
                        "Gemini model %s unavailable (%s); failing over.",
                        model,
                        exc.status_code,
                    )
                    continue
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_error = exc
                self._cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                logger.warning("Gemini transient error on %s (%s); failing over.", model, exc)
                continue
            except Exception as exc:
                last_error = exc
                self._cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                logger.warning("Unexpected error on Gemini model %s (%s); failing over.", model, exc)
                continue

            content = (completion.choices[0].message.content or "").strip()
            if not content:
                last_error = ValueError(f"Empty content from {model}")
                self._cooldown_until[model] = time.monotonic() + COOLDOWN_SECONDS
                logger.warning("Empty response from %s; failing over.", model)
                continue

            latency_ms = (time.perf_counter() - start) * 1000.0
            self._active_model = model
            self._cooldown_until.pop(model, None)
            usage = getattr(completion, "usage", None)
            return LLMResponse(
                content=content,
                model=getattr(completion, "model", model) or model,
                latency_ms=latency_ms,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            )

        raise RuntimeError(
            f"Không thể gọi Gemini API trên các model dự phòng. Lỗi gần nhất: {last_error}"
        )


# Backward-compatible alias
OpenRouterClient = GeminiClient
