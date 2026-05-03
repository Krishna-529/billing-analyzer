import json
from typing import Any

from openai import OpenAI

from app.core.settings import settings


class LLMError(RuntimeError):
    pass


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    return cleaned


def call_llm_json(prompt: str) -> dict[str, Any]:
    provider = settings.llm_provider.lower()
    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMError("missing_openai_api_key")

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.responses.create(
            model=settings.openai_model,
            input=prompt,
            temperature=0.0,
        )
        content = response.output_text
    elif provider == "gemini":
        if not settings.gemini_api_key:
            raise LLMError("missing_gemini_api_key")
        try:
            from google import genai
        except ImportError as exc:
            raise LLMError("gemini_sdk_not_installed") from exc

        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
        )
        content = response.text or ""
    else:
        raise LLMError("unsupported_llm_provider")

    cleaned = _strip_fences(content)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError("json_parse_failed") from exc
