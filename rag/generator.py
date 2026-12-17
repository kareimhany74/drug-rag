"""Answer generation with the Google Gemini API (``google-genai`` SDK)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Sequence

from rag.vector_index import Hit as RetrievedChunk
from rag.prompts import JUDGE_PROMPT, SYSTEM_PROMPT, build_user_prompt, format_context
from utils.helpers import get_logger, redact_secrets

logger = get_logger(__name__)


class GeneratorUnavailable(RuntimeError):
    """No API key or SDK - generation cannot run."""


class GenerationError(RuntimeError):
    """The API call failed."""


@dataclass
class GenerationResult:
    text: str
    model: str
    seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None


class GeminiGenerator:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float | None = None,
        max_output_tokens: int = 0,
        retries: int = 2,
    ) -> None:
        if not api_key:
            raise GeneratorUnavailable(
                "GEMINI_API_KEY is not set. Add it to the .env file in the project folder and restart the app."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on install
            raise GeneratorUnavailable("google-genai is not installed. Run: pip install -r requirements.txt") from exc
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.retries = retries

    def _config(self, system_instruction: str | None, temperature: float | None = None):
        kwargs: dict = {}
        chosen = self.temperature if temperature is None else temperature
        if chosen is not None:  # None = the model's own default
            kwargs["temperature"] = float(chosen)
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if self.max_output_tokens and self.max_output_tokens > 0:
            kwargs["max_output_tokens"] = int(self.max_output_tokens)
        return self._types.GenerateContentConfig(**kwargs)

    def _call(self, contents: str, system_instruction: str | None, temperature: float | None = None) -> GenerationResult:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            started = time.time()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._config(system_instruction, temperature),
                )
            except Exception as exc:  # noqa: BLE001 - SDK raises several error types
                last_error = exc
                message = redact_secrets(str(exc))
                retryable = any(code in message for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                logger.warning("Gemini call failed (attempt %d): %s", attempt + 1, message[:300])
                if retryable and attempt < self.retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise GenerationError(_friendly_error(message, self.model)) from None

            text = (getattr(response, "text", None) or "").strip()
            finish = None
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                finish = str(getattr(candidates[0], "finish_reason", "") or "")
            if not text:
                feedback = getattr(response, "prompt_feedback", None)
                raise GenerationError(
                    "Gemini returned an empty answer"
                    + (f" (finish reason: {finish})" if finish else "")
                    + (f" (prompt feedback: {feedback})" if feedback else "")
                    + ". Try again, rephrase, or raise GEMINI_MAX_OUTPUT_TOKENS."
                )
            usage = getattr(response, "usage_metadata", None)
            return GenerationResult(
                text=text,
                model=self.model,
                seconds=time.time() - started,
                prompt_tokens=getattr(usage, "prompt_token_count", None),
                output_tokens=getattr(usage, "candidates_token_count", None),
                finish_reason=finish,
            )
        raise GenerationError(_friendly_error(redact_secrets(str(last_error)), self.model))  # pragma: no cover

    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        history: Sequence[dict] | None = None,
    ) -> GenerationResult:
        prompt = build_user_prompt(question, chunks, history)
        result = self._call(prompt, SYSTEM_PROMPT)
        logger.info(
            "Gemini %s answered in %.1fs (prompt tokens=%s, output tokens=%s)",
            result.model,
            result.seconds,
            result.prompt_tokens,
            result.output_tokens,
        )
        return result

    def judge_faithfulness(self, question: str, answer: str, chunks: Sequence[RetrievedChunk]) -> dict:
        """LLM-as-judge faithfulness score (used by the evaluation module)."""
        prompt = JUDGE_PROMPT.format(context=format_context(chunks), question=question, answer=answer)
        result = self._call(prompt, None, temperature=0.0)
        match = re.search(r"\{.*\}", result.text, flags=re.DOTALL)
        if not match:
            return {"faithfulness": None, "raw": result.text[:500]}
        try:
            data = json.loads(match.group(0))
            score = data.get("faithfulness")
            data["faithfulness"] = float(score) if score is not None else None
            return data
        except (json.JSONDecodeError, TypeError, ValueError):
            return {"faithfulness": None, "raw": result.text[:500]}


def list_generation_models(api_key: str) -> list[str]:
    """Names of models available to this key that support generateContent."""
    if not api_key:
        raise GeneratorUnavailable("GEMINI_API_KEY is not set.")
    from google import genai

    client = genai.Client(api_key=api_key)
    names = []
    try:
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None) or []
            name = str(getattr(model, "name", "")).removeprefix("models/")
            if name.startswith("gemini") and (not actions or "generateContent" in actions):
                names.append(name)
    except Exception as exc:  # noqa: BLE001
        raise GenerationError(_friendly_error(redact_secrets(str(exc)), "")) from None
    return sorted(set(names))


def _friendly_error(message: str, model: str) -> str:
    lowered = message.lower()
    if "api key" in lowered or "api_key" in lowered or "permission" in lowered or "401" in message or "403" in message:
        return "Gemini rejected the API key. Check GEMINI_API_KEY (Vercel: Settings → Environment Variables, then redeploy). Details: " + message[:300]
    if "404" in message or "not found" in lowered:
        return (
            f"The model '{model}' was not found or is not available to your key. Pick another model in the "
            "settings panel. Details: " + message[:300]
        )
    if "429" in message or "quota" in lowered or "resource_exhausted" in lowered:
        return "Gemini rate limit or quota reached. Wait a minute and try again. Details: " + message[:300]
    return "Gemini request failed: " + message[:400]
