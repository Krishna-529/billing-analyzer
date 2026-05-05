# SmartMed Billing Analyzer

An intelligent medical billing extraction service that parses invoices from raw text or scanned images, normalizes currency amounts, and classifies them into structured financial categories (`total_bill`, `paid`, `due`, `discount`, `tax`, `advance`, `refund`). Built with a rule-first + LLM-fallback hybrid pipeline and a deterministic safety harness to catch arithmetic contradictions before they reach the caller.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Pipeline Stages](#pipeline-stages)
- [API Reference](#api-reference)
- [Setup & Installation](#setup--installation)
- [Configuration](#configuration)
- [Sample Requests](#sample-requests)
- [Safety Guardrails](#safety-guardrails)
- [Running Tests](#running-tests)

---

## Features

- **Dual input modes** — plain text or uploaded/base64-encoded image
- **OpenCV image preprocessing** — CLAHE contrast enhancement, Gaussian denoising, adaptive thresholding, and automatic deskewing before OCR
- **Spatial-aware OCR** — Tesseract `image_to_data` with per-word bounding boxes; terminal-column filtering to focus on amount columns
- **OCR correction layer** — context-sensitive substitution of common OCR confusables (`l→1`, `O→0`, `S→5`, `B→8`)
- **Rule-first classification** — keyword taxonomy for 7 label types including Hindi-English mixed terms; LLM is only called when rules are ambiguous or return `unknown`
- **LLM fallback** — Gemini 2.0 Flash (or OpenAI) with context snippets passed per amount span; MD5-keyed in-process cache to avoid duplicate calls
- **Anti-hallucination filter** — rejects any LLM-returned value that was not present in the normalizer's output
- **Arithmetic reconciliation** — infers the missing leg of `total = paid + due` when exactly two of the three are known; flags contradictions beyond ±1 INR rounding tolerance
- **Provenance attachment** — each returned amount carries the raw-text snippet it was extracted from
- **Per-stage debug endpoints** — inspect OCR, extraction, normalization, classification, and finalization independently
- **`/health` endpoint** — reports LLM key presence, Tesseract availability, and OpenCV availability

---

## Architecture

```
                         ┌──────────────────────────────────────────────────┐
                         │                  POST /process                   │
                         │            (text | base64_image | file)          │
                         └──────────────────────┬───────────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Stage 0 — OCR  (image input only)         │
                          │  preprocess_image.py  →  ocr_service.py    │
                          │  • CLAHE + denoise + adaptive threshold     │
                          │  • Deskew via Hough line detection          │
                          │  • pytesseract image_to_data (OEM/PSM/DPI) │
                          │  • Returns: raw_text, ocr_confidence,       │
                          │            spatial_tokens (bbox per word)   │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Stage 1 — Token Extraction                │
                          │  token_extractor.py                         │
                          │  • Regex scan: AMOUNT_RE, PLAIN_RE, PCT_RE │
                          │  • _is_valid_context: drops receipt IDs,   │
                          │    phone numbers, pure dates, long digits   │
                          │  • _filter_by_terminal_peak: spatial bbox  │
                          │    clustering → keeps right-margin amounts  │
                          │  • Returns: raw_tokens, spans, currency    │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Stage 2 — Normalization                   │
                          │  normalizer.py                              │
                          │  • Indian comma format → float             │
                          │  • _apply_ocr_corrections (char subst.)    │
                          │  • build_spatial_context: row label +      │
                          │    column header → context string per span │
                          │  • Returns: normalized floats + spans      │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Stage 3 — Classification                  │
                          │                                             │
                          │  classifier_rules.py (runs first)          │
                          │  • Keyword taxonomy: 7 label types         │
                          │  • Unique match → confidence 1.0           │
                          │  • Ambiguous / missing → needs_llm = True  │
                          │                    │                        │
                          │           (if needs_llm)                   │
                          │                    ▼                        │
                          │  classifier_llm.py                          │
                          │  • Sends context snippets per span         │
                          │  • Gemini 2.0 Flash / OpenAI               │
                          │  • MD5 cache; strict-mode retry            │
                          │  • Returns: {total_bill, paid, due}        │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Safety Harness  (core/safety_harness.py)  │
                          │  • anti_hallucination_filter: rejects LLM  │
                          │    values absent from normalizer output     │
                          │  • reconcile_amounts: infers missing leg   │
                          │    of total = paid + due                    │
                          │  • math_integrity_check: flags delta > 5%  │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │  Stage 4 — Provenance & Consolidation      │
                          │  provenance.py  →  _consolidate_amounts    │
                          │  • Attaches raw-text snippet to each amount│
                          │  • Recomputes total_bill = paid + due      │
                          │  • Returns exactly 3 canonical amounts     │
                          └─────────────────────┬──────────────────────┘
                                                │
                          ┌─────────────────────▼──────────────────────┐
                          │           ResponseEnvelope                  │
                          │  { status, currency, amounts[] }           │
                          │  amounts: [{type, value, source}]          │
                          └────────────────────────────────────────────┘
```

---

## Project Structure

```
SmartMed Billing Analyzer/
├── app/
│   ├── main.py                   # FastAPI app; CORS; /health endpoint
│   ├── api/
│   │   ├── routes_process.py     # POST /process — full pipeline
│   │   └── routes_stages.py     # Debug endpoints: /ocr /extract /normalize /classify /finalize
│   ├── core/
│   │   ├── llm_client.py        # Unified Gemini / OpenAI caller; JSON fence stripper
│   │   ├── logging.py           # Structured log_event / log_stage helpers
│   │   ├── safety_harness.py    # Anti-hallucination, reconcile, math check
│   │   └── settings.py          # Pydantic settings from env vars
│   ├── models/
│   │   ├── requests.py          # Input models (ProcessRequest, ClassifyRequest …)
│   │   ├── stage1.py            # Stage1Output, TokenSpan
│   │   ├── stage2.py            # Stage2Output
│   │   ├── stage3.py            # Stage3Output, ClassifiedAmount
│   │   └── final.py             # FinalAmount, FinalOutput, ResponseEnvelope
│   ├── services/
│   │   ├── preprocess_image.py  # OpenCV: CLAHE, denoise, threshold, deskew
│   │   ├── ocr_service.py       # Tesseract image_to_data; spatial token list
│   │   ├── token_extractor.py   # Regex extraction; spatial peak filter; context builder
│   │   ├── normalizer.py        # Float parsing; OCR char correction; context attachment
│   │   ├── classifier_rules.py  # Keyword taxonomy classification
│   │   ├── classifier_llm.py    # LLM classification with cache and retry
│   │   └── provenance.py        # Source snippet attachment
│   └── utils/
│       ├── currency.py          # Currency symbol/hint detection
│       └── regexes.py           # AMOUNT_RE, PLAIN_RE, PCT_RE
├── tests/
│   ├── test_process_e2e.py
│   ├── test_safety_harness.py
│   ├── test_stage1.py
│   ├── test_stage2.py
│   ├── test_stage3.py
│   └── test_edge_cases.py
└── requirements.txt
```

---

## Pipeline Stages

### Stage 0 — Image Preprocessing & OCR
`preprocess_image.py` runs the following OpenCV chain on the raw image bytes before handing off to Tesseract:

1. **Grayscale conversion** — strips color noise irrelevant to text
2. **Upscaling** — 2× bicubic resize when the image is smaller than 1600px on either axis
3. **CLAHE** — Contrast Limited Adaptive Histogram Equalization (clipLimit 2.0, 8×8 tiles)
4. **Non-local means denoising** — removes scanner/photo grain
5. **Adaptive Gaussian thresholding** — binarises the image with a 31-pixel block size
6. **Deskew** — Hough line detection estimates median angle; rotates if skew is within ±15°

`ocr_service.py` then calls `pytesseract.image_to_data` with configurable `--oem`, `--psm`, and `--dpi` flags, collecting per-word confidence scores and bounding boxes for downstream spatial analysis.

### Stage 1 — Token Extraction
`token_extractor.py` scans the OCR text with three ordered regex patterns (currency-prefixed amounts, plain decimals, percentage values). Candidate tokens are filtered by `_is_valid_context`, which rejects:
- Single-character tokens
- 5–7 digit strings with no decimal or comma (likely receipt IDs)
- Tokens adjacent to `/` or `-` (likely dates or ranges)
- Sequences longer than 8 digits with no separator

When spatial bounding boxes are available, `_filter_by_terminal_peak` clusters tokens by their right-edge x-coordinate and retains only those in the right 60% of the page — the column where billing totals appear.

### Stage 2 — Normalization
`normalizer.py` converts each token to a float, handling Indian comma notation (e.g. `1,20,000`). `_apply_ocr_corrections` substitutes common OCR confusables character-by-character, but only when `_numeric_context` confirms the surrounding characters are predominantly numeric. Each normalized span is enriched with a `context` string built by `build_spatial_context`: same-row label text and nearest column header are combined into a short human-readable snippet that travels with the span through the rest of the pipeline.

### Stage 3 — Classification
`classifier_rules.py` matches the 120-character window around each span against a keyword taxonomy covering `total_bill`, `paid`, `due`, `discount`, `tax`, `advance`, and `refund` (including Hindi-English mixed terms). A unique match yields confidence 1.0; ambiguity or no match sets `needs_llm = True`.

When the LLM is invoked, `classifier_llm.py` sends a JSON payload containing the context snippet for every span. The Gemini (or OpenAI) model returns `{total_bill, paid, due}` values. Responses are MD5-keyed in an in-process cache; a strict-mode retry (prompt prefixed with `{`) is attempted on parse failure before falling back to the rule results.

### Safety Harness
Three deterministic checks run after classification:

| Check | Logic |
|---|---|
| `anti_hallucination_filter` | Drops any LLM-returned value that differs by more than 0.005 from every value in the normalizer's output |
| `reconcile_amounts` | When exactly two of `{total, paid, due}` are present, infers the third at confidence 0.75 |
| `math_integrity_check` | Flags `paid + due ≠ total` when the relative delta exceeds 5%; in `strict_mode` this returns HTTP 500 |

### Stage 4 — Provenance & Consolidation
`provenance.py` attaches a raw-text snippet (`text: '...'`) to each amount so callers can verify the extraction. `_consolidate_amounts` in `routes_process.py` then recomputes `total_bill = Σ paid + last due` arithmetically, returning exactly three canonical amounts regardless of how many payment lines the bill contained.

---

## API Reference

### `POST /process`
Full pipeline. Accepts one of:
- JSON `{ "text": "..." }`
- JSON `{ "base64_image": "<base64 string>" }`
- `multipart/form-data` with a `file` field (JPEG/PNG)

**Response**
```json
{
  "status": "ok",
  "currency": "INR",
  "amounts": [
    { "type": "total_bill", "value": 1200.0, "source": "Sum of credits (1000.00) + due (200.00)" },
    { "type": "paid",       "value": 1000.0, "source": "text: 'Paid: 1000'" },
    { "type": "due",        "value": 200.0,  "source": "text: 'Due: 200'" }
  ]
}
```

Possible `status` values: `ok` | `no_amounts_found` | `pipeline_error`

---

### Debug Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `GET /health` | GET | LLM key, Tesseract, OpenCV readiness |
| `POST /ocr` | POST | Run OCR only; returns raw text + confidence + spatial tokens |
| `POST /extract` | POST | Run token extraction on raw text |
| `POST /normalize` | POST | Normalize a list of raw token strings |
| `POST /classify` | POST | Classify normalized spans (rules + optional LLM) |
| `POST /finalize` | POST | Attach provenance to classified amounts |

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- Tesseract OCR (`tesseract` binary on PATH, or set `TESSERACT_CMD`)
- OpenCV system dependencies (usually satisfied by `opencv-python`)

### Local

```bash
git clone <repo-url>
cd SmartMed\ Billing\ Analyzer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Set at minimum one LLM key:
export GEMINI_API_KEY="your-key-here"
# or
export OPENAI_API_KEY="your-key-here"
export LLM_PROVIDER="openai"

uvicorn app.main:app --reload --port 8000
```

Health check: `curl http://localhost:8000/health`

---

## Configuration

All settings are read from environment variables at startup.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_API_KEY` | — | Required when provider is `gemini` |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite-preview` | Gemini model name |
| `OPENAI_API_KEY` | — | Required when provider is `openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `STRICT_MODE` | `false` | `true` → arithmetic contradiction returns an error instead of a warning |
| `TESSERACT_CMD` | _(system PATH)_ | Absolute path to the `tesseract` binary |
| `OCR_PSM` | `6` | Tesseract page segmentation mode |
| `OCR_OEM` | `3` | Tesseract OCR engine mode |
| `OCR_DPI` | `300` | DPI hint passed to Tesseract |
| `LOG_LLM_PAYLOAD` | `false` | `true` → logs full LLM prompt to stdout |

---

## Sample Requests

### Text input (curl)
```bash
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{"text": "Total Bill: INR 5400 | Paid: 4000 | Balance Due: 1400"}'
```

### Image upload (curl)
```bash
curl -X POST http://localhost:8000/process \
  -F "file=@/path/to/bill.jpg"
```

### Base64 image (curl)
```bash
IMAGE_B64=$(base64 -w 0 /path/to/bill.png)
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d "{\"base64_image\": \"$IMAGE_B64\"}"
```

### Stage-level debug — extract only
```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Net Payable: 8250.00  GST: 750.00"}'
```

---

## Safety Guardrails

The system is designed so that the LLM can never introduce values that were not present in the original document:

1. **Anti-hallucination filter** — every value in the LLM response is cross-checked against the normalizer's float list with a 0.005 tolerance. Invented values are silently dropped and the gap is filled by the rule-based result.
2. **Arithmetic reconciliation** — missing amounts are inferred deterministically (`paid = total − due`, etc.) rather than asked from the model.
3. **Math integrity check** — a post-classification delta check ensures `paid + due ≈ total` within 5%. In strict mode the request fails; in default mode a structured warning is included in the pipeline log.
4. **Provenance** — every returned amount carries the exact text snippet it was derived from, enabling human auditors to verify the extraction.

---

## Running Tests

```bash
pytest tests/ -v
```

Tests cover the full pipeline end-to-end (`test_process_e2e.py`), safety harness logic (`test_safety_harness.py`), and each stage in isolation.