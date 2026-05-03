from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_process import router as process_router
from app.api.routes_stages import router as stage_router
from app.core.settings import settings

VERSION = "1.0.0"

app = FastAPI(title="SmartMed Billing Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(process_router)
app.include_router(stage_router)


@app.get("/health")
async def health_check():
    llm_ready = _llm_ready()
    tesseract_ready = _dependency_available("pytesseract")
    opencv_ready = _dependency_available("cv2")
    return {
        "status": "ok",
        "version": VERSION,
        "llm_provider": settings.llm_provider,
        "llm_ready": llm_ready,
        "tesseract_ready": tesseract_ready,
        "opencv_ready": opencv_ready,
    }


def _dependency_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def _llm_ready() -> bool:
    provider = settings.llm_provider.lower()
    if provider == "openai":
        return bool(settings.openai_api_key)
    if provider == "gemini":
        return bool(settings.gemini_api_key)
    return False
