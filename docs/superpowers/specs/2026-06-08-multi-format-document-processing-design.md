# Multi-Format Document Processing Upgrade

## Context

Current system only accepts `.txt` files, reads them as plain strings, splits with `RecursiveCharacterTextSplitter`, and stores in Chroma. Real-world documents (PDF reports, Word contracts, Excel sheets, PPTs, scanned images) are not supported. Tables get destroyed during naive text splitting, and scanned documents yield zero text.

## Goals

- Accept PDF, DOCX, PPTX, XLSX, MD, TXT, PNG, JPG, BMP, TIFF files
- Parse each format with appropriate tools (Unstructured, native reads, OCR)
- Preserve tables as intact Markdown chunks
- Extract text from scanned documents via Alibaba Cloud OCR
- Minimal changes to existing chain (RagService, VectorStoreService, app_chat.py unchanged)

## Non-Goals

- PDF export, document generation, or format conversion
- Real-time collaborative editing
- On-premise OCR (PaddleOCR) — user chose cloud OCR

---

## Architecture

```
app_upload.py
    │  file_bytes + filename
    ▼
DocumentParser.parse(file_bytes, suffix) → List[DocumentElement]
    │
    ├─ .pdf/.docx/.pptx/.xlsx → Unstructured partition()
    │     └─ fallback: if extracted text < 50 chars → AliyunOCRService
    ├─ .md → MarkdownLoader (read with open, preserve formatting)
    ├─ .txt → plain read
    └─ .png/.jpg/.jpeg/.bmp/.tiff → AliyunOCRService
    │
    ▼
SmartChunker (in KnowledgeBaseService)
    │  chunk_by_title from Unstructured elements
    │  detect table elements → Markdown table → mark chunk_type="table"
    │  title elements → merge short titles, keep long ones standalone
    │  text elements → RecursiveCharacterTextSplitter for oversized chunks
    │
    ▼
Chroma vector store (unchanged)
    │  metadata: chunk_type, page_number, heading, source, create_time
```

## Components

### 1. DocumentParser (`knowledge_base.py`)

```python
class DocumentParser:
    def parse(self, file_bytes: bytes, filename: str) -> List[DocumentElement]:
        """Dispatch by suffix, return list of typed elements."""
```

- `_parse_with_unstructured()` — calls `partition()` for PDF/DOCX/PPTX/XLSX
- `_parse_markdown()` — reads as UTF-8 text, preserves heading markers
- `_parse_text()` — plain `decode("utf-8")`
- `_parse_image_ocr()` — sends bytes to AliyunOCRService, returns text element
- `_parse_scanned_pdf_fallback()` — if Unstructured returns near-empty text, rasterize pages via `pdf2image` and OCR each page

### 2. AliyunOCRService (`ocr_service.py`)

Wraps Alibaba Cloud OCR API (`RecognizeGeneral` or `RecognizeDocument`). Config from env vars:
- `ALIBABA_CLOUD_ACCESS_KEY_ID`
- `ALIBABA_CLOUD_ACCESS_KEY_SECRET`

### 3. SmartChunker (in `KnowledgeBaseService`)

Input: `List[DocumentElement]`. Output: `List[Chunk]` with metadata.

- Table elements: convert to Markdown table string → mark `chunk_type="table"` → no further splitting
- Title elements: < 50 chars → merge into next text element; >= 50 chars → standalone chunk with `chunk_type="title"`
- Text elements: if len > `max_spliter_char_number` (default 1000) → `RecursiveCharacterTextSplitter.split_text()`; otherwise keep as-is

### 4. `upload_by_str` replacement: `upload_by_file(file_bytes, filename)`

Replaces the old `upload_by_str` in `KnowledgeBaseService`. Calls `DocumentParser.parse()` → `SmartChunker.chunk()` → `chroma.add_texts()`. MD5 dedup now operates on the parsed+chunked content.

---

## Config Changes (`config_data.py`)

| Key | Default | Purpose |
|-----|---------|---------|
| `allowed_file_types` | `["pdf","docx","pptx","xlsx","md","txt","png","jpg","jpeg","bmp","tiff"]` | File types accepted by upload |
| `ocr_min_text_length` | `50` | Threshold to trigger OCR fallback for PDFs |
| `ocr_max_file_size_mb` | `10` | Max image/scan file size for OCR |

---

## File Changes

| File | Change |
|------|--------|
| `knowledge_base.py` | Add `DocumentParser`, `SmartChunker`; replace `upload_by_str` with `upload_by_file` |
| `ocr_service.py` | New file — `AliyunOCRService` |
| `config_data.py` | Add new config keys |
| `app_upload.py` | Update `type` filter, pass `file_bytes` instead of decoded string |
| `.env` | Add `ALIBABA_CLOUD_ACCESS_KEY_ID`, `ALIBABA_CLOUD_ACCESS_KEY_SECRET` |

## Risks

- `unstructured` library has heavy dependencies (libreoffice, poppler, tesseract). Pinned versions in requirements.
- Alibaba OCR costs scale with file volume. The `ocr_max_file_size_mb` cap prevents accidental large uploads.
- PDF rasterization (`pdf2image`) requires poppler on the host system.
