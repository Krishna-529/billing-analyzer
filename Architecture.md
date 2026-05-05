# AI-Powered Amount Detection in Medical Documents

**Version 1.0 · Final**  
**Stack:** FastAPI · Python  
**Approach:** OCR + Deterministic + LLM Hybrid  
**Plum Benefits SDE Intern Assignment**

---

## 01 Overview

This document specifies the final architecture for PS4: a backend service that extracts, normalizes, classifies, and traces financial amounts from medical bills and receipts — both typed text and scanned/crumpled images. The pipeline is spec-aligned (Step 1→4), deterministic where possible, and uses the LLM only where it adds measurable value over rule-based logic.

The architecture is the result of iterative review: an initial all-LLM design was evaluated, a revised hybrid design was proposed, each component was accepted or partially accepted, and two missing features (duplicate value handling, `pipeline_halted_at`) were identified and incorporated. This document is the final consolidated specification.

---

## 02 Design Principles

**1. Deterministic-first**  
Token extraction, digit-error correction, and currency detection use regex and rule-based logic. LLM is reserved for tasks where rules provably fail: ambiguous context, conflicting labels, duplicate values.

**2. Spec-aligned stages**  
Each stage produces its own output schema with its own confidence score. Stages are independently callable. The spec's Step 1→4 boundary is preserved exactly.

**3. Anti-hallucination by construction**  
Every LLM-produced value is cross-referenced against the deterministic normalized list before it can reach the final output. Values not in that list are hard-rejected.

**4. Provenance as a first-class concern**  
Token spans are captured at extraction time and carried through all stages. Provenance in Stage 4 is a mechanical span lookup, not a fuzzy LLM search.

---

## 03 High-Level Flow

```
Client (text or image)
↓
POST /process
↓
API Gateway · Validation · Request ID
↓
Input Router
↓
TEXT PATH                        IMAGE PATH
raw_text (conf = 1.0)            Preprocess → Tesseract → raw_text + ocr_conf
↓
Stage 1: Token Extraction          (deterministic)
↓
Guardrail: no_amounts_found → halt + return
↓
Stage 2: Normalization             (deterministic)
↓
Stage 3: Classification            (rules → LLM fallback)
↓
Safety Harness: schema + anti-hallucination + math check
↓
Stage 4: Provenance + Final Assembly  (code only)
↓
Response envelope (status, stages, currency, amounts)
```

---

## 04 Layers

### 4.1 API Gateway Layer — `FASTAPI`

Accepts two input shapes: JSON body `{"text": "..."}` for typed input, and `multipart/form-data` file upload for images (PNG/JPEG). Base64-in-JSON is also accepted as a fallback.

- Generates a UUID `request_id` on every incoming request and attaches it to the logging context for full-pipeline traceability.
- Validates input: exactly one of text or image must be present, non-empty, within size limits, correct file type for images.
- Timing middleware records elapsed time per stage and attaches it to the final response envelope.
- Global exception handler catches any unhandled error and returns `{"status": "pipeline_error", "message": "...", "pipeline_halted_at": "unknown"}` — never a raw stack trace.
- CORS middleware enabled for demo frontend compatibility.
- All inputs and outputs at every layer are typed via Pydantic models. Malformed payloads never reach pipeline logic.

### 4.2 Input Router — `PYTHON`

The fork point between text and image paths. The router sets `ocr_confidence = 1.0` for text inputs (no extraction uncertainty). Image inputs are passed to the OCR layer. Both paths produce the same `raw_text` string consumed by Stage 1.

### 4.3 OCR Layer — `TESSERACT + OPENCV`

Handles the image path only. Runs a fixed preprocessing pipeline before Tesseract to maximize accuracy on noisy medical bills.

**Preprocessing sequence:**
- Convert to grayscale.
- `cv2.fastNlMeansDenoising` to remove salt-and-pepper noise from crumpled or low-res scans.
- Adaptive thresholding (`cv2.adaptiveThreshold`) to handle uneven lighting across the document.
- Optional deskew using Hough transform to correct rotation of up to ~15 degrees.

**Confidence derivation:** Tesseract is called with `--psm 6` and output type TSV via `image_to_data`. This returns per-word confidence scores from 0–100. The OCR layer computes `ocr_confidence = mean(word_confs) / 100`, ignoring words with confidence `-1` (non-text regions). This is a real signal, not a placeholder.

---

## 05 Pipeline Stages

### Stage 1 — OCR / Text Extraction → Raw Token Extraction `DETERMINISTIC`

Takes `raw_text` from the input router. Extracts numeric candidates and a currency hint using deterministic regex, with span tracking for every token.

**Currency detection** (priority order, stops at first match):
- `₹` symbol → `"INR"`
- `Rs` keyword (case-insensitive) → `"INR"`
- `INR` keyword → `"INR"`
- `रु` (Devanagari) → `"INR"`
- `USD` / `$` → `"USD"`
- Default: `"INR"` (given problem domain context)

**Numeric token regex:**
```python
# Amounts with comma/space thousands separators
AMOUNT_RE = r'\b\d{1,3}(?:[,\s]\d{2,3})*(?:\.\d{1,2})?\b'

# Plain integers / floats
PLAIN_RE = r'\b\d+(?:\.\d+)?\b'

# Percentages (kept separate, excluded from normalized_amounts)
PCT_RE = r'\b\d+(?:\.\d+)?%\b'
```

Each match stores `(token_string, start_char, end_char)`. These spans are carried through all subsequent stages and are the basis for provenance in Stage 4.

**Confidence:** For text input, `confidence = ocr_confidence` (1.0). A small penalty of −0.05 per 5% corrupt characters (non-ASCII, OCR artifact characters) is applied, floored at 0.5. Corrupt character ratio is `len([c for c in raw_text if ord(c) > 127 or c in '|}{\\']) / len(raw_text)`.

#### GUARDRAIL · NO_AMOUNTS_FOUND

If `raw_tokens` is empty or contains zero valid numeric-looking tokens after extraction: halt the pipeline immediately. Return:
```json
{
  "status": "no_amounts_found",
  "reason": "document too noisy",
  "pipeline_halted_at": "stage_1",
  "request_id": "..."
}
```
Do not proceed to Stage 2.

**Output schema:**
```json
{
  "raw_tokens": ["1200", "1000", "200", "10%"],
  "currency_hint": "INR",
  "confidence": 0.74,
  "_spans": [{"token": "1200", "start": 12, "end": 16}, ...]
}
```
> `_spans` is internal and stripped from the API response.

---

### Stage 2 — Normalization `DETERMINISTIC`

Takes `raw_tokens` (excluding percentage tokens) and converts them to integers or floats. All normalization is deterministic — no LLM call.

**Operations applied in order per token:**
- Strip currency symbols and whitespace.
- Remove comma/space thousand separators: `"1,200"` → `"1200"`.
- Apply OCR digit-letter corrections only in numeric context (i.e. when the character is surrounded by digits or is the only non-digit in an otherwise numeric string): `l/I → 1`, `O → 0`, `S → 5`, `B → 8`. Each substitution is counted.
- Attempt `int()` parse; fall back to `float()`; if both fail, mark token as unresolvable (excluded from output, counted against confidence).

**Confidence heuristic:**
```
normalization_conf = 1.0
  − 0.04 × (number of character substitutions made)
  − 0.10 × (number of unresolvable tokens)
  floored at 0.40
```

**Output schema:**
```json
{
  "normalized_amounts": [1200, 1000, 200],
  "normalization_confidence": 0.82
}
```

---

### Stage 3 — Context Classification `RULES → LLM FALLBACK`

Labels each normalized amount using a fixed taxonomy. Uses rule-based classification first; the LLM is only invoked as a fallback for ambiguous cases.

**Fixed taxonomy:** `total_bill`, `paid`, `due`, `discount`, `tax`, `advance`, `refund`, `unknown`

**Rule-based classifier (first pass):** For each token, extract a ±40 character context window from `raw_text` using the stored span. Apply keyword mapping:

```python
LABEL_KEYWORDS = {
    "total_bill": ["total", "grand total", "net amount", "bill amount"],
    "paid":       ["paid", "received", "payment"],
    "due":        ["due", "balance", "outstanding", "pending"],
    "discount":   ["discount", "concession"],
    "tax":        ["tax", "gst", "vat", "cgst", "sgst"],
    "advance":    ["advance", "deposit"],
    "refund":     ["refund", "reversal"],
}
```

**LLM fallback triggers** — the LLM is called if any of the following are true:
- No keyword found near a token (label would default to `unknown`).
- Multiple conflicting keywords found near the same token.
- The same numeric value appears more than once in `normalized_amounts` (duplicate value).

The LLM receives: `raw_text`, the full `normalized_amounts` list with span context for each, and the fixed taxonomy. It must return JSON only, with `type` from the taxonomy and a `label_confidence` per entry.

#### DUPLICATE VALUE HANDLING

If the same value (e.g. `1000`) appears twice in `normalized_amounts`, the rule classifier will produce a conflict. The LLM receives both occurrences with their distinct span contexts. If the LLM also cannot differentiate them, both are kept in the output with their distinct sources. They are never deduplicated. A `warnings` field is added: `"duplicate_value": [1000]`.

**Output schema:**
```json
{
  "amounts": [
    {"type": "total_bill", "value": 1200, "label_confidence": 0.92},
    {"type": "paid",       "value": 1000, "label_confidence": 0.95},
    {"type": "due",        "value": 200,  "label_confidence": 0.91}
  ],
  "confidence": 0.80,
  "warnings": []
}
```

---

### Stage 4 — Provenance + Final Assembly `CODE ONLY`

No LLM call. Uses stored token spans to extract provenance snippets and assembles the final output.

**Provenance strategy:** For each classified amount, take its `(start, end)` span. Expand left by up to 20 characters to capture the label keyword (e.g. `"Total: "`). Trim to the nearest word boundary. The result is the `source` string.

- Verify the snippet is a literal substring of `raw_text`. If it is: `"source": "text: 'Total: INR 1200'"`.
- If substring check fails (can happen on aggressively preprocessed OCR text): `"source": "unresolved"` and reduce that entry's `label_confidence` by 0.10.
- Currency is normalized to ISO code (`INR`, `USD`, etc.) regardless of source representation (`₹`, `Rs`, `INR`).

**Final output schema:**
```json
{
  "currency": "INR",
  "amounts": [
    {"type": "total_bill", "value": 1200, "source": "text: 'Total: INR 1200'"},
    {"type": "paid",       "value": 1000, "source": "text: 'Paid: 1000'"},
    {"type": "due",        "value": 200,  "source": "text: 'Due: 200'"}
  ],
  "status": "ok"
}
```

---

## 06 Safety Harness

The safety harness is implemented in `core/safety_harness.py` and runs as a post-processing pass after Stage 3, before Stage 4. It is deterministic and has no LLM calls.

### H1 — Anti-hallucination Check `HARD REJECT`

Every value in the Stage 3 amounts list must appear in `normalized_amounts` from Stage 2. Comparison uses numeric equality (not string matching), with a tolerance of ±0.005 for float values.

Any amount whose value is not in `normalized_amounts` is hard-rejected: removed from the output entirely. A `warnings` entry is appended: `"hallucinated_value_rejected": [value]`. This check cannot be bypassed.

### H2 — Math Integrity Check `SOFT WARN`

If `total_bill`, `paid`, and `due` are all present in the classified amounts, verify:

```
|paid + due − total_bill| / total_bill ≤ 0.05  (5% tolerance)
```

If this check fails: do not hard-reject. Instead, append to `warnings`: `"math_check_failed": {"total": 1200, "paid": 1000, "due": 200, "delta": 0}` and reduce `pipeline_confidence` by 0.08. This is a soft signal — bills sometimes have rounding or tax inclusions that break the simple equation.

A `strict_mode` flag (default `false`) can be set in settings to make this a hard halt for applications where math integrity is non-negotiable.

### H3 — LLM JSON Reliability Wrapper `RETRY LOGIC`

Every LLM call is wrapped in `llm_client.py` with the following reliability chain:

- Strip markdown code fences (` ```json `, ` ``` `) before parsing.
- Attempt `json.loads()`. If it succeeds, validate against the stage's Pydantic model.
- If parsing fails or Pydantic validation fails: retry once with a stricter prompt suffix: *"Respond with a raw JSON object only. No markdown, no explanation, no preamble. Begin your response with the opening brace."*
- If the second attempt also fails: fall back to the rule-based classifier result (for Stage 3) or return `{"status": "pipeline_error", "pipeline_halted_at": "stage_3"}` if rule-based result is also unavailable.

### H4 — Schema Enforcement `PYDANTIC`

Every stage input and output is a Pydantic model. Each model uses `model_config = ConfigDict(extra='forbid')` so unexpected fields are rejected. Stage outputs cannot reach the next stage if they fail validation — the pipeline halts with a structured error rather than propagating bad data.

---

## 07 Confidence Scoring

Every stage produces its own confidence score. The pipeline produces a final `pipeline_confidence` as a weighted average:

```
pipeline_confidence =
    0.30 × ocr_confidence
  + 0.30 × normalization_confidence
  + 0.40 × classification_confidence
  − 0.08  if math_check_failed
  − 0.05  per unresolvable provenance snippet
  floored at 0.10
```

Classification confidence is the mean of per-amount `label_confidence` values returned by Stage 3 (either from the rule classifier, which returns 1.0 for exact keyword matches, or from the LLM per-item scores).

**Why classification carries 40% weight:** Classification is the stage with the highest variance — a single mislabeled amount (e.g. `due` vs `paid`) is a more consequential error than a slightly noisy OCR confidence. Weighting it higher makes `pipeline_confidence` more sensitive to the errors that actually matter.

---

## 08 Response Envelope

Every response from `/process` uses a fixed envelope structure, regardless of success or failure. The `stages` object exposes intermediate outputs for transparency during evaluation.

```json
{
  "request_id": "uuid-...",
  "status": "ok",
  "pipeline_halted_at": null,
  "pipeline_confidence": 0.76,
  "elapsed_ms": {"ocr": 312, "stage_1": 8, "stage_2": 4, "stage_3": 890, "stage_4": 3},
  "warnings": [],
  "stages": {
    "stage_1": { },
    "stage_2": { },
    "stage_3": { }
  },
  "currency": "INR",
  "amounts": [
    {"type": "total_bill", "value": 1200, "source": "text: 'Total: INR 1200'"},
    ...
  ]
}
```

> `status` values: `ok` | `no_amounts_found` | `pipeline_error`  
> `pipeline_halted_at` is always present. It is `null` on success. On failure it names exactly which stage triggered the halt.

---

## 09 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/process` | Full pipeline. Primary demo endpoint. Accepts text or image. Returns full envelope. |
| `POST` | `/ocr` | Image → `raw_text` + `ocr_confidence` only. For OCR quality testing. |
| `POST` | `/extract` | `text` → Stage 1 output. Token extraction only. |
| `POST` | `/normalize` | `raw_tokens` → Stage 2 output. Normalization only. |
| `POST` | `/classify` | `raw_text` + `normalized_amounts` → Stage 3 output. Classification only. |
| `POST` | `/finalize` | `classified_amounts` + `raw_text` → Stage 4 output. Provenance attachment only. |
| `GET`  | `/health` | Service health check. Returns version, LLM reachability, Tesseract availability. |

> **Demo strategy:** Show `/process` in the screen recording — it demonstrates the full pipeline in one call. Use the stage endpoints in `curl` examples in the README to demonstrate modular design and independent testability. The `/health` endpoint verifies dependencies are live at the start of the demo.

---

## 10 Repository Structure

```
app/
├── main.py                    ← FastAPI app, middleware, startup
├── api/
│   ├── routes_process.py      ← /process endpoint
│   └── routes_stages.py       ← /extract /normalize /classify /finalize /ocr
├── models/
│   ├── requests.py            ← ProcessRequest, StageRequest Pydantic models
│   ├── stage1.py              ← Stage1Output, TokenSpan
│   ├── stage2.py              ← Stage2Output
│   ├── stage3.py              ← Stage3Output, ClassifiedAmount
│   └── final.py               ← FinalOutput, ResponseEnvelope
├── services/
│   ├── ocr_service.py         ← Tesseract wrapper, TSV confidence extraction
│   ├── preprocess_image.py    ← OpenCV pipeline
│   ├── token_extractor.py     ← Regex extraction + span tracking
│   ├── normalizer.py          ← Digit correction + parse
│   ├── classifier_rules.py    ← Keyword-based classifier
│   ├── classifier_llm.py      ← LLM fallback, prompt templates
│   └── provenance.py          ← Span lookup + snippet extraction
├── core/
│   ├── settings.py            ← Env vars, LLM config, strict_mode flag
│   ├── logging.py             ← Structured JSON logging with request_id
│   ├── llm_client.py          ← Gemini/Claude wrapper, retry, fence stripping
│   └── safety_harness.py      ← H1 anti-hallucination, H2 math check
└── utils/
    ├── currency.py            ← ISO normalization, symbol/keyword map
    └── regexes.py             ← Compiled regex patterns
tests/
├── test_stage1.py
├── test_stage2.py
├── test_stage3.py
├── test_safety_harness.py
└── test_process_e2e.py
requirements.txt
README.md
```

> **Separation of `classifier_rules.py` and `classifier_llm.py`:** Keeping the rule and LLM classifiers as distinct service files makes the fallback boundary explicit in code, not just in comments. It also lets you unit-test the rule classifier in complete isolation from the LLM, and swap the LLM provider (Gemini → Claude → OpenAI) without touching the rule logic.

---

## 11 Key Architectural Decisions

### D1 — Deterministic normalization over LLM normalization `ACCEPTED`

OCR digit correction (`l→1`, `O→0` etc.) is a finite, well-understood substitution set. A deterministic pass with a per-substitution confidence penalty is more reliable, faster, and fully testable without API calls. An LLM doing the same job introduces variability with no benefit.

### D2 — Hybrid classifier (rules → LLM fallback) over all-LLM classification `ACCEPTED`

Rule-based classification for clear keywords is faster, cheaper, and auditable. The LLM is only invoked for genuinely ambiguous cases. In a production billing context, most documents have explicit keywords ("Total", "Paid", "Due") and the LLM is never called. This pattern scales to high volume without proportional API cost growth.

### D3 — Token span tracking from Stage 1 `ACCEPTED`

Capturing `(start, end)` character indices at extraction time and carrying them through all stages makes Stage 4 provenance a mechanical O(1) lookup per token. The alternative — asking the LLM to find provenance snippets — is unreliable and introduces a hallucination risk for what should be a deterministic operation.

### D4 — Stages 2 and 3 kept separate `PARTIALLY REVISED`

An earlier design merged Stages 2 and 3 into a single LLM call for latency savings. This was revised: since normalization is fully deterministic (no LLM), and the spec explicitly defines separate output schemas for each stage with distinct confidence scores, keeping them separate is the correct choice for spec alignment and independent testability. The latency cost is negligible since Stage 2 makes no API call.

### D5 — `pipeline_halted_at` field in all responses `ADDED`

Not present in the initial design. Added after review. Every response includes `pipeline_halted_at: null | "stage_name"`. This makes it trivial to distinguish "failed at OCR" from "failed at classification" in logs, in the demo, and in production monitoring — which is essential for a financial document processor where failure triage time matters.

### D6 — Explicit duplicate value handling `ADDED`

Not present in either initial design. Added after review. When the same numeric value appears multiple times in `normalized_amounts`, both occurrences are preserved with distinct sources rather than deduplicated. If the LLM cannot resolve them, both entries appear in the output with a `warnings.duplicate_value` flag. This is the safe behavior for a financial document — losing an amount entry is worse than surfacing an ambiguity.