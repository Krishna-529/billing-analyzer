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
    tesseract_cmd: str | None = os.getenv("TESSERACT_CMD")
    ocr_psm: int = int(os.getenv("OCR_PSM", "6"))
    ocr_oem: int = int(os.getenv("OCR_OEM", "3"))
    ocr_dpi: int = int(os.getenv("OCR_DPI", "300"))
    log_llm_payload: bool = os.getenv("LOG_LLM_PAYLOAD", "false").lower() == "true"


settings = Settings()
