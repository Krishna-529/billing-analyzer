from pydantic import BaseModel
import os


class Settings(BaseModel):
    model_config = {
        "extra": "forbid",
    }

    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    strict_mode: bool = os.getenv("STRICT_MODE", "false").lower() == "true"


settings = Settings()
