import base64
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.requests import ClassifyRequest, ExtractRequest, FinalizeRequest, NormalizeRequest
from app.models.stage1 import Stage1Output, TokenSpan
from app.models.stage2 import Stage2Output
from app.models.stage3 import Stage3Output, ClassifiedAmount
from app.models.final import FinalOutput, FinalAmount
from app.services.classifier_llm import classify_with_llm
from app.services.classifier_rules import classify_by_rules
from app.services.normalizer import normalize_tokens
from app.services.ocr_service import ocr_image
from app.services.provenance import attach_provenance
from app.services.token_extractor import extract_tokens

router = APIRouter()


@router.post("/ocr")
async def ocr_endpoint(file: UploadFile | None = File(default=None), payload: dict | None = None):
    if file is None and payload is None:
        raise HTTPException(status_code=400, detail="image_required")

    if payload and "base64_image" in payload:
        image_bytes = base64.b64decode(payload["base64_image"])
    elif file:
        image_bytes = await file.read()
    else:
        raise HTTPException(status_code=400, detail="image_required")

    raw_text, ocr_confidence, spatial_tokens = ocr_image(image_bytes)
    return {"raw_text": raw_text, "ocr_confidence": ocr_confidence, "spatial_tokens": spatial_tokens}


@router.post("/extract", response_model=Stage1Output)
async def extract_endpoint(payload: ExtractRequest):
    return extract_tokens(payload.text, 1.0, [])


@router.post("/normalize", response_model=Stage2Output)
async def normalize_endpoint(payload: NormalizeRequest):
    stage2, _ = normalize_tokens(payload.raw_tokens, _spans_from_tokens(payload.raw_tokens), "", [])
    return stage2


@router.post("/classify", response_model=Stage3Output)
async def classify_endpoint(payload: ClassifyRequest):
    normalized_spans = payload.spans or []
    rule_results, needs_llm, warnings = classify_by_rules(payload.raw_text, normalized_spans)
    if needs_llm:
        classified = classify_with_llm(payload.raw_text, normalized_spans)
    else:
        classified = rule_results

    amounts = [
        ClassifiedAmount(type=str(item["type"]), value=float(item["value"]), label_confidence=float(item["label_confidence"]))
        for item in classified
    ]
    confidence = 0.0
    if amounts:
        confidence = sum(item.label_confidence for item in amounts) / len(amounts)

    return Stage3Output(amounts=amounts, confidence=round(confidence, 4), warnings=warnings)


@router.post("/finalize", response_model=FinalOutput)
async def finalize_endpoint(payload: FinalizeRequest):
    final_amounts, _ = attach_provenance(payload.raw_text, payload.classified_amounts, payload.spans or [])
    return FinalOutput(currency="INR", amounts=final_amounts, status="ok")


def _spans_from_tokens(raw_tokens: list[str]) -> list[TokenSpan]:
    spans = []
    cursor = 0
    for token in raw_tokens:
        start = cursor
        end = cursor + len(token)
        spans.append(TokenSpan(token=token, start=start, end=end))
        cursor = end + 1
    return spans
