import base64
import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.core.logging import log_event, log_stage
from app.core.settings import settings
from app.core.safety_harness import anti_hallucination_filter, math_integrity_check, reconcile_amounts
from app.models.final import FinalAmount, ResponseEnvelope
from app.models.requests import ProcessRequest
from app.services.classifier_llm import classify_with_llm
from app.services.classifier_rules import classify_by_rules
from app.services.normalizer import normalize_tokens
from app.services.ocr_service import ocr_image
from app.services.provenance import attach_provenance
from app.services.token_extractor import extract_tokens

router = APIRouter()


@router.post("/process", response_model=ResponseEnvelope)
async def process_document(
    request: Request,
    payload: ProcessRequest | None = None,
    file: UploadFile | None = File(default=None),
) -> ResponseEnvelope:
    request_id = str(uuid.uuid4())
    log_event("request_received", request_id)

    if payload is None and file is None:
        payload = await _load_json_payload(request)

    if payload is None and file is None:
        raise HTTPException(status_code=400, detail="text_or_image_required")

    if payload and file:
        raise HTTPException(status_code=400, detail="provide_only_one_input")

    if payload and payload.text and payload.base64_image:
        raise HTTPException(status_code=400, detail="provide_only_one_input")

    elapsed: dict[str, int] = {}
    pipeline_start = time.perf_counter()

    try:
        if payload and payload.text:
            raw_text = payload.text
            ocr_confidence = 1.0
            spatial_tokens = []
        elif payload and payload.base64_image:
            image_bytes = base64.b64decode(payload.base64_image)
            raw_text, ocr_confidence, spatial_tokens = _time_it(
                elapsed, "ocr", lambda: ocr_image(image_bytes)
            )
        elif file:
            image_bytes = await file.read()
            raw_text, ocr_confidence, spatial_tokens = _time_it(
                elapsed, "ocr", lambda: ocr_image(image_bytes)
            )
        else:
            raise HTTPException(status_code=400, detail="invalid_input")

        stage1 = _time_it(
            elapsed, "stage_1", lambda: extract_tokens(raw_text, ocr_confidence, spatial_tokens)
        )
        log_stage(
            "1",
            request_id,
            {"token_count": len(stage1.raw_tokens), "currency": stage1.currency_hint},
        )
        if not stage1.raw_tokens:
            return ResponseEnvelope(
                status="no_amounts_found",
                currency=None,
                amounts=None,
            )

        stage2, normalized_spans = _time_it(
            elapsed,
            "stage_2",
            lambda: normalize_tokens(stage1.raw_tokens, stage1.spans or [], raw_text, spatial_tokens),
        )
        log_stage(
            "2",
            request_id,
            {"amount_count": len(stage2.normalized_amounts), "conf": stage2.normalization_confidence},
        )

        rule_results, needs_llm, warnings = _time_it(
            elapsed,
            "stage_3",
            lambda: classify_by_rules(raw_text, normalized_spans),
        )

        if needs_llm:
            classified = classify_with_llm(
                raw_text,
                normalized_spans,
                rule_fallback=rule_results,
                request_id=request_id,
            )
        else:
            classified = rule_results

        filtered, h1_warnings = anti_hallucination_filter(
            classified_amounts=classified,
            normalized_amounts=stage2.normalized_amounts,
        )
        warnings.extend(h1_warnings)

        filtered, reconcile_warnings = reconcile_amounts(filtered)
        warnings.extend(reconcile_warnings)
        ok, math_warning = math_integrity_check(filtered)
        if math_warning:
            warnings.append(math_warning)

        stage3_conf = _classification_confidence(filtered)
        log_stage("3", request_id, {"needs_llm": needs_llm, "conf": stage3_conf})

        final_amounts, provenance_warnings = _time_it(
            elapsed,
            "stage_4",
            lambda: attach_provenance(raw_text, filtered, normalized_spans),
        )
        log_stage("4", request_id, {"unresolved_count": len(provenance_warnings)})
        warnings.extend(provenance_warnings)

        pipeline_confidence = _pipeline_confidence(
            ocr_confidence=ocr_confidence,
            normalization_confidence=stage2.normalization_confidence,
            classification_confidence=stage3_conf,
            warnings=warnings,
        )

        summary_amounts = _consolidate_amounts(final_amounts)
        return ResponseEnvelope(
            status="ok",
            currency=stage1.currency_hint,
            amounts=summary_amounts,
        )
    except HTTPException:
        raise
    except Exception as exc:
        log_event("pipeline_error", request_id, {"error": str(exc)})
        return ResponseEnvelope(
            status="pipeline_error",
            currency=None,
            amounts=None,
        )


def _classification_confidence(classified: list[dict[str, object]]) -> float:
    if not classified:
        return 0.0
    values = [float(item.get("label_confidence", 0.0)) for item in classified]
    return round(sum(values) / len(values), 4)


def _pipeline_confidence(
    ocr_confidence: float,
    normalization_confidence: float,
    classification_confidence: float,
    warnings: list[dict[str, object]],
) -> float:
    score = (0.30 * ocr_confidence) + (0.30 * normalization_confidence) + (0.40 * classification_confidence)
    if any("math_check_failed" in w for w in warnings):
        score -= 0.08
    unresolved_count = sum(1 for w in warnings if "provenance_unresolved" in w)
    score -= 0.05 * unresolved_count
    return max(0.10, round(score, 4))


def _strip_internal_fields(classified: list[dict[str, object]]) -> list[dict[str, object]]:
    cleaned = []
    for item in classified:
        cleaned.append(
            {
                "type": item.get("type"),
                "value": item.get("value"),
                "label_confidence": item.get("label_confidence", 0.0),
            }
        )
    return cleaned


def _finalize_elapsed(elapsed: dict[str, int], start: float) -> dict[str, int]:
    total_ms = int((time.perf_counter() - start) * 1000)
    elapsed["total"] = total_ms
    return elapsed


def _time_it(elapsed: dict[str, int], key: str, func: Any):
    start = time.perf_counter()
    result = func()
    elapsed[key] = int((time.perf_counter() - start) * 1000)
    return result


async def _load_json_payload(request: Request) -> ProcessRequest | None:
    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type:
        return None

    try:
        body = await request.body()
        if not body:
            return None
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None

    try:
        return ProcessRequest.model_validate(data)
    except Exception:
        return None


def _consolidate_amounts(amounts: list[FinalAmount]) -> list[FinalAmount]:
    """Consolidate raw classified amounts into exactly three summary entries.

    Implements the invariant: total_bill = sum(paid) + last(due).
    This is more robust than trusting OCR to correctly read a single
    'Total' field, which is frequently garbled in medical documents.
    """
    paid_items = [item for item in amounts if item.type == "paid"]
    due_items = [item for item in amounts if item.type == "due"]

    sum_paid = round(sum(item.value for item in paid_items), 2)
    final_due = round(due_items[-1].value, 2) if due_items else 0.0
    calculated_total = round(sum_paid + final_due, 2)

    paid_sources = ", ".join(f"{item.value:.2f}" for item in paid_items)
    due_source = due_items[-1].source if due_items else "derived"

    return [
        FinalAmount(
            type="total_bill",
            value=calculated_total,
            source=f"Sum of credits ({paid_sources}) + due ({final_due:.2f})",
        ),
        FinalAmount(
            type="paid",
            value=sum_paid,
            source=f"Total of {len(paid_items)} credit(s): {paid_sources}",
        ),
        FinalAmount(
            type="due",
            value=final_due,
            source=due_source,
        ),
    ]
