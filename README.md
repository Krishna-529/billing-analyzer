# SmartMed Billing Analyzer

FastAPI service for AI-powered amount detection in medical bills and receipts. This implementation follows the architecture in Architecture.md and the staged pipeline (OCR -> normalization -> context classification -> final output).

## Features
- Text or image input (PNG/JPEG)
- Deterministic token extraction and normalization
- Rules-first classification with LLM fallback
- Safety harness: anti-hallucination and math integrity checks
- Provenance strings derived from original text spans

## Setup

### 1) Create and activate a virtual environment
```bash
python -m venv .venv
.\.venv\Scripts\activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Run the API
```bash
uvicorn app.main:app --reload
```

## Docker
```bash
docker build -t smartmed-billing .
docker run -p 8000:8000 smartmed-billing
```

Or with Docker Compose:
```bash
docker compose up --build
```

## Ngrok (demo share)
```bash
ngrok http 8000
```
Use the HTTPS forwarding URL in your demo video and for API calls.

## Environment Variables
- `GEMINI_API_KEY`: Gemini API key for LLM fallback
- `GEMINI_MODEL`: Model name (default: gemini-3.1-flash-lite-preview)
- `LLM_PROVIDER`: Set to `gemini`
- `OPENAI_API_KEY`: OpenAI API key (optional fallback)
- `OPENAI_MODEL`: Model name (default: gpt-4o-mini)
- `STRICT_MODE`: `true` to hard-fail math integrity check
- `TESSERACT_CMD`: Full path to tesseract binary (Windows only if not in PATH)
- `OCR_DPI`: OCR DPI hint (default: 300)
- `OCR_PSM`: Tesseract page segmentation mode (default: 6)
- `OCR_OEM`: Tesseract engine mode (default: 3)

## Endpoints
- `POST /process` - full pipeline (text or image)
- `POST /ocr` - OCR only
- `POST /extract` - stage 1
- `POST /normalize` - stage 2
- `POST /classify` - stage 3
- `POST /finalize` - stage 4
- `GET /health`

## Sample curl

### /process (text)
```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Total: INR 1200 | Paid: 1000 | Due: 200\"}"
```

### /process (image)
```bash
curl -X POST http://127.0.0.1:8000/process \
  -F "file=@sample_bill.jpg"
```

### /extract
```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Total: INR 1200 | Paid: 1000 | Due: 200\"}"
```

### /normalize
```bash
curl -X POST http://127.0.0.1:8000/normalize \
  -H "Content-Type: application/json" \
  -d "{\"raw_tokens\":[\"1200\",\"1000\",\"200\"]}"
```

### /classify
```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d "{\"raw_text\":\"Total: INR 1200 | Paid: 1000 | Due: 200\",\"normalized_amounts\":[1200,1000,200],\"spans\":[{\"span_id\":0,\"value\":1200,\"start\":10,\"end\":14},{\"span_id\":1,\"value\":1000,\"start\":22,\"end\":26},{\"span_id\":2,\"value\":200,\"start\":34,\"end\":37}] }"
```

### /finalize
```bash
curl -X POST http://127.0.0.1:8000/finalize \
  -H "Content-Type: application/json" \
  -d "{\"raw_text\":\"Total: INR 1200 | Paid: 1000 | Due: 200\",\"classified_amounts\":[{\"span_id\":0,\"type\":\"total_bill\",\"value\":1200},{\"span_id\":1,\"type\":\"paid\",\"value\":1000},{\"span_id\":2,\"type\":\"due\",\"value\":200}],\"spans\":[{\"span_id\":0,\"value\":1200,\"start\":10,\"end\":14},{\"span_id\":1,\"value\":1000,\"start\":22,\"end\":26},{\"span_id\":2,\"value\":200,\"start\":34,\"end\":37}] }"
```

## Demo Recording
- Start the server
- Call `/health`
- Call `/process` with a text sample and an image sample

## Notes
- OCR requires local Tesseract installed and accessible in PATH.
- For Windows, install Tesseract from the official distribution and set `TESSDATA_PREFIX` if needed.
