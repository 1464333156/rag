# Multi-Format Document Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade document ingestion from TXT-only to multi-format (PDF/DOCX/PPTX/XLSX/MD/images) with table preservation, smart chunking, and Alibaba Cloud OCR.

**Architecture:** New `DocumentParser` dispatches by file suffix to the right parser (Unstructured for office docs, plain read for MD/TXT, OCR for images). Parsed elements feed into `SmartChunker` which converts tables to Markdown and keeps them intact. `upload_by_file` replaces `upload_by_str` as the entry point.

**Tech Stack:** `unstructured`, `python-docx`, `openpyxl`, `markdown`, `pdf2image`, `alibabacloud_ocr_api20210707`, `pandas` (for HTML-to-Markdown table conversion)

---

### Task 1: Add new dependencies

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add `unstructured` and OCR/table dependencies to requirements.txt**

Add these entries under the "可选优化依赖" section at the end of `requirements.txt`:

```text
# ===================== 多格式文档解析（文档处理升级） =====================
# 核心多格式解析库 (PDF/DOCX/PPTX/XLSX/images)
unstructured>=0.15.0,<0.17.0
# Unstructured的PDF底层解析器（支持扫描件文本提取）
unstructured[pdf]>=0.15.0,<0.17.0
# Markdown格式表格输出（表格元素转换为Markdown表格）
tabulate>=0.9.0
# HTML表格解析（Unstructured输出的HTML表格转DataFrame再转Markdown）
pandas>=2.0.0
# PDF页面转图片（扫描件OCR预处理）
pdf2image>=1.17.0
# 阿里云OCR SDK（扫描件文字识别）
alibabacloud_ocr_api20210707>=3.0.0
```

- [ ] **Step 2: Install the new dependencies**

Run: `pip install unstructured[pdf] tabulate pandas pdf2image alibabacloud_ocr_api20210707`

Expected: All packages install without errors.

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "feat: add multi-format document processing dependencies"
```

---

### Task 2: Add new config keys

**Files:**
- Modify: `config_data.py`

- [ ] **Step 1: Add new configuration constants to config_data.py**

After the existing `max_spliter_char_number` line (line 25), add:

```python
# 多格式文档处理配置
allowed_file_types = ["pdf", "docx", "pptx", "xlsx", "md", "txt", "png", "jpg", "jpeg", "bmp", "tiff"]
ocr_min_text_length = 50          # PDF提取文字少于此值时触发OCR回退
ocr_max_file_size_mb = 10         # OCR处理的单文件最大体积(MB)
```

After the `dashscope_api_key` line (line 37), add:

```python
# 阿里云OCR配置
alibabacloud_access_key_id = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID", "")
alibabacloud_access_key_secret = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET", "")
```

- [ ] **Step 2: Add .env entries**

Read `.env` first to see existing entries, then append:

```
ALIBABA_CLOUD_ACCESS_KEY_ID=YOUR_ALIBABA_AK_ID
ALIBABA_CLOUD_ACCESS_KEY_SECRET=YOUR_ALIBABA_AK_SECRET
```

- [ ] **Step 3: Verify config loads**

Run: `python -c "import config_data; print(config_data.allowed_file_types); print(config_data.alibabacloud_access_key_id[:4] + '****')"`

Expected: Prints the allowed file types list and masked key ID prefix.

- [ ] **Step 4: Commit**

```bash
git add config_data.py .env
git commit -m "feat: add multi-format and OCR config keys"
```

---

### Task 3: Create AliyunOCRService

**Files:**
- Create: `ocr_service.py`
- Create: `tests/test_ocr_service.py`

- [ ] **Step 1: Write the test file**

Create `tests/test_ocr_service.py`:

```python
import pytest
import base64
from unittest.mock import patch, MagicMock
from ocr_service import AliyunOCRService


def test_ocr_service_initialization():
    service = AliyunOCRService(
        access_key_id="test_id",
        access_key_secret="test_secret"
    )
    assert service.access_key_id == "test_id"
    assert service.access_key_secret == "test_secret"


def test_ocr_service_recognize_image_returns_text():
    service = AliyunOCRService(
        access_key_id="test_id",
        access_key_secret="test_secret"
    )

    mock_response = MagicMock()
    mock_response.body.data.content = "识别出的文本内容"
    mock_response.body.request_id = "req-123"

    with patch.object(service, "_client") as mock_client:
        mock_client.recognize_advanced.return_value = mock_response

        # Create a minimal valid PNG bytes
        minimal_png = (
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01'
            b'\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f'
            b'\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
        )
        result = service.recognize(minimal_png)

        assert "识别出的文本内容" in result
        mock_client.recognize_advanced.assert_called_once()


def test_ocr_service_empty_result():
    service = AliyunOCRService(
        access_key_id="test_id",
        access_key_secret="test_secret"
    )

    mock_response = MagicMock()
    mock_response.body.data.content = ""

    with patch.object(service, "_client") as mock_client:
        mock_client.recognize_advanced.return_value = mock_response

        result = service.recognize(b"fake image bytes")

        assert result == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ocr_service.py -v`

Expected: FAIL — module `ocr_service` not found.

- [ ] **Step 3: Implement AliyunOCRService**

Create `ocr_service.py`:

```python
from alibabacloud_ocr_api20210707.client import Client
from alibabacloud_ocr_api20210707.models import RecognizeAdvancedRequest
from alibabacloud_tea_openapi.models import Config as AlibabaConfig
import base64


class AliyunOCRService(object):
    def __init__(self, access_key_id: str, access_key_secret: str):
        self.access_key_id = access_key_id
        self.access_key_secret = access_key_secret

        self._config = AlibabaConfig(
            access_key_id=access_key_id,
            access_key_secret=access_key_secret,
            endpoint="ocr-api.cn-hangzhou.aliyuncs.com",
        )
        self._client = Client(self._config)

    def recognize(self, image_bytes: bytes) -> str:
        if not image_bytes:
            return ""

        base64_image = base64.b64encode(image_bytes).decode("utf-8")

        request = RecognizeAdvancedRequest(body=base64_image)
        response = self._client.recognize_advanced(request)

        content = response.body.data.content
        return content if content else ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ocr_service.py -v`

Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add ocr_service.py tests/test_ocr_service.py
git commit -m "feat: add AliyunOCRService for scanned document OCR"
```

---

### Task 4: Implement DocumentParser

**Files:**
- Modify: `knowledge_base.py`
- Create: `tests/test_knowledge_base.py`

- [ ] **Step 1: Write the tests**

Create `tests/test_knowledge_base.py`:

```python
import pytest
from unittest.mock import patch, MagicMock
from knowledge_base import DocumentParser, DocumentElement


def _make_unstructured_element(element_type, text, page_number=1):
    """Helper to create a mock Unstructured element."""
    elem = MagicMock()
    elem.to_dict.return_value = {"type": element_type, "text": text}
    elem.category = element_type
    elem.text = text
    elem.metadata = MagicMock()
    elem.metadata.page_number = page_number
    elem.metadata.text_as_html = None
    return elem


class TestDocumentParser:
    def test_parse_txt_file(self):
        parser = DocumentParser()
        elements = parser.parse("Hello World".encode("utf-8"), "doc.txt")
        assert len(elements) == 1
        assert elements[0].type == "text"
        assert elements[0].text == "Hello World"

    def test_parse_md_file(self):
        md_content = "# Title\n\nSome paragraph."
        parser = DocumentParser()
        elements = parser.parse(md_content.encode("utf-8"), "readme.md")
        assert len(elements) == 1
        assert "# Title" in elements[0].text

    def test_parse_txt_cleans_null_bytes(self):
        parser = DocumentParser()
        elements = parser.parse(b"text\x00with\x00nulls", "file.txt")
        assert "\x00" not in elements[0].text

    def test_parse_pdf_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            _make_unstructured_element("Title", "Report Title"),
            _make_unstructured_element("NarrativeText", "Some content here."),
        ]

        with patch("knowledge_base.partition") as mock_partition:
            mock_partition.return_value = mock_elements
            elements = parser.parse(b"%PDF-1.4 fake pdf", "report.pdf")

            assert len(elements) == 2
            assert elements[0].type == "Title"
            assert elements[0].text == "Report Title"
            assert elements[1].type == "NarrativeText"
            assert elements[1].page_number == 1

    def test_parse_docx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            _make_unstructured_element("NarrativeText", "Word content.", page_number=1),
        ]

        with patch("knowledge_base.partition") as mock_partition:
            mock_partition.return_value = mock_elements
            elements = parser.parse(b"PK fake docx", "contract.docx")

            assert len(elements) == 1
            assert elements[0].type == "NarrativeText"
            mock_partition.assert_called_once()

    def test_parse_pptx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            _make_unstructured_element("Title", "Slide 1 Title"),
            _make_unstructured_element("NarrativeText", "Bullet point"),
        ]

        with patch("knowledge_base.partition") as mock_partition:
            mock_partition.return_value = mock_elements
            elements = parser.parse(b"PPTX binary", "slides.pptx")

            assert len(elements) == 2

    def test_parse_xlsx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            _make_unstructured_element("Table", "A\tB\n1\t2", page_number=1),
        ]

        with patch("knowledge_base.partition") as mock_partition:
            mock_partition.return_value = mock_elements
            elements = parser.parse(b"XLSX binary", "data.xlsx")

            assert len(elements) == 1
            assert elements[0].type == "Table"

    def test_parse_image_triggers_ocr(self):
        parser = DocumentParser()

        with patch("knowledge_base.AliyunOCRService") as MockOCR:
            mock_ocr = MagicMock()
            mock_ocr.recognize.return_value = "OCR extracted text"
            MockOCR.return_value = mock_ocr

            elements = parser.parse(b"\x89PNG fake image", "scan.png")

            assert len(elements) == 1
            assert elements[0].type == "text"
            assert "OCR extracted text" in elements[0].text
            mock_ocr.recognize.assert_called_once()

    def test_parse_pdf_fallback_to_ocr_when_empty(self):
        parser = DocumentParser()

        mock_empty_elem = _make_unstructured_element("NarrativeText", "   ", page_number=1)

        with patch("knowledge_base.partition") as mock_partition:
            mock_partition.return_value = [mock_empty_elem]

            with patch.object(parser, "_parse_scanned_pdf_fallback") as mock_fallback:
                mock_fallback.return_value = [
                    DocumentElement(type="text", text="OCR page 1", page_number=1)
                ]

                elements = parser.parse(b"%PDF-1.4 scanned pdf", "scanned.pdf")
                mock_fallback.assert_called_once()
                assert elements[0].text == "OCR page 1"

    def test_parse_unknown_extension_defaults_to_text(self):
        parser = DocumentParser()
        elements = parser.parse(b"log line\n", "output.log")
        assert len(elements) == 1
        assert elements[0].type == "text"

    def test_parse_empty_file(self):
        parser = DocumentParser()
        elements = parser.parse(b"", "empty.txt")
        assert elements == []

    def test_parse_ocr_max_size_exceeded(self):
        parser = DocumentParser()
        elements = parser.parse(b"x" * (11 * 1024 * 1024), "huge.png")
        assert elements == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_knowledge_base.py -v`

Expected: FAIL — `ImportError: cannot import name 'DocumentParser'`.

- [ ] **Step 3: Implement DocumentParser in knowledge_base.py**

Add to the top of `knowledge_base.py`, after the existing imports:

```python
from dataclasses import dataclass, field
from typing import List, Optional
import config_data
from ocr_service import AliyunOCRService
from unstructured.partition.auto import partition


@dataclass
class DocumentElement:
    type: str
    text: str
    page_number: int = 1
    metadata: dict = field(default_factory=dict)


class DocumentParser(object):
    _IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}
    _UNSTRUCTURED_EXTENSIONS = {"pdf", "docx", "pptx", "xlsx"}
    _PLAIN_TEXT_EXTENSIONS = {"md", "txt"}

    def __init__(self):
        self._ocr_service: Optional[AliyunOCRService] = None

    @property
    def ocr_service(self) -> AliyunOCRService:
        if self._ocr_service is None:
            self._ocr_service = AliyunOCRService(
                access_key_id=config_data.alibabacloud_access_key_id,
                access_key_secret=config_data.alibabacloud_access_key_secret,
            )
        return self._ocr_service

    def parse(self, file_bytes: bytes, filename: str) -> List[DocumentElement]:
        if not file_bytes:
            return []

        suffix = self._get_extension(filename)

        if suffix in self._PLAIN_TEXT_EXTENSIONS:
            return self._parse_plain_text(file_bytes, suffix)
        elif suffix in self._UNSTRUCTURED_EXTENSIONS:
            return self._parse_with_unstructured(file_bytes, suffix, filename)
        elif suffix in self._IMAGE_EXTENSIONS:
            return self._parse_image_ocr(file_bytes)
        else:
            return self._parse_plain_text(file_bytes, suffix)

    def _get_extension(self, filename: str) -> str:
        return filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"

    def _parse_plain_text(self, file_bytes: bytes, suffix: str) -> List[DocumentElement]:
        text = file_bytes.decode("utf-8", errors="replace")
        text = text.replace("\x00", "")
        if not text.strip():
            return []
        return [DocumentElement(type="text", text=text)]

    def _parse_with_unstructured(self, file_bytes: bytes, suffix: str, filename: str) -> List[DocumentElement]:
        import tempfile
        import os

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            raw_elements = partition(filename=tmp_path)

            total_text = "".join(
                getattr(e, "text", "") or ""
                for e in raw_elements
            ).strip()

            if len(total_text) < config_data.ocr_min_text_length and suffix == "pdf":
                return self._parse_scanned_pdf_fallback(file_bytes)

            elements = []
            for e in raw_elements:
                e_dict = e.to_dict()
                info = getattr(e, "metadata", None)
                page_number = getattr(info, "page_number", 1) if info else 1

                # For Table elements, extract HTML from metadata
                extra_meta = {}
                if e_dict.get("type") == "Table":
                    text_as_html = getattr(info, "text_as_html", None) if info else None
                    if text_as_html:
                        extra_meta["text_as_html"] = text_as_html

                    # Unstructured Table text is TSV by default; preserve it
                    table_text = getattr(e, "text", "") or ""
                    extra_meta["is_table"] = True

                    elements.append(DocumentElement(
                        type="Table",
                        text=table_text,
                        page_number=page_number,
                        metadata=extra_meta,
                    ))
                else:
                    elements.append(DocumentElement(
                        type=e_dict.get("type", "NarrativeText"),
                        text=getattr(e, "text", "") or "",
                        page_number=page_number,
                        metadata=extra_meta,
                    ))

            return elements

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _parse_image_ocr(self, file_bytes: bytes) -> List[DocumentElement]:
        if len(file_bytes) > config_data.ocr_max_file_size_mb * 1024 * 1024:
            return []

        text = self.ocr_service.recognize(file_bytes)
        if not text.strip():
            return []
        return [DocumentElement(type="text", text=text)]

    def _parse_scanned_pdf_fallback(self, file_bytes: bytes) -> List[DocumentElement]:
        import tempfile
        import os
        from pdf2image import convert_from_bytes

        elements = []

        try:
            images = convert_from_bytes(file_bytes, dpi=200)
        except Exception:
            return []

        for i, image in enumerate(images):
            import io
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            img_bytes = buf.getvalue()

            if len(img_bytes) > config_data.ocr_max_file_size_mb * 1024 * 1024:
                continue

            text = self.ocr_service.recognize(img_bytes)
            if text.strip():
                elements.append(DocumentElement(
                    type="text",
                    text=text,
                    page_number=i + 1,
                ))

        return elements
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_knowledge_base.py -v`

Expected: All 12 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: add DocumentParser with multi-format dispatch and OCR"

```

---

### Task 5: Implement SmartChunker and table Markdown conversion

**Files:**
- Modify: `knowledge_base.py`
- Modify: `tests/test_knowledge_base.py`

- [ ] **Step 1: Add SmartChunker tests**

Append to `tests/test_knowledge_base.py`:

```python
class TestSmartChunker:
    def test_table_element_converts_to_markdown_and_stays_intact(self):
        from knowledge_base import SmartChunker, DocumentElement, Chunk
        import pandas as pd

        chunker = SmartChunker(max_chunk_size=1000)

        # Create a table element with HTML table in metadata
        table_html = "<table><thead><tr><th>Name</th><th>Qty</th></tr></thead><tbody><tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></tbody></table>"
        elem = DocumentElement(
            type="Table",
            text="Name\tQty\nA\t10\nB\t20",
            page_number=1,
            metadata={"is_table": True, "text_as_html": table_html},
        )

        chunks = chunker.chunk([elem], source_filename="data.xlsx")

        assert len(chunks) == 1
        assert chunks[0].metadata["chunk_type"] == "table"
        assert "| Name | Qty |" in chunks[0].text
        assert "| A | 10 |" in chunks[0].text

    def test_title_short_merged_into_next_text(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="Title", text="Short title", page_number=1),
            DocumentElement(type="NarrativeText", text="Content follows the title.", page_number=1),
        ]

        chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert len(chunks) == 1
        assert "Short title" in chunks[0].text
        assert "Content follows the title" in chunks[0].text

    def test_long_title_becomes_standalone_chunk(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=1000)
        long_title = "This is a very long title that exceeds fifty characters total" * 2
        elements = [
            DocumentElement(type="Title", text=long_title, page_number=1),
        ]

        chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert len(chunks) == 1
        assert chunks[0].metadata["chunk_type"] == "title"

    def test_text_oversized_gets_split(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=100)

        long_text = "Each sentence is here. " * 20
        elements = [
            DocumentElement(type="NarrativeText", text=long_text, page_number=1),
        ]

        chunks = chunker.chunk(elements, source_filename="doc.txt")

        assert len(chunks) > 1  # should be split

    def test_text_under_limit_not_split(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="NarrativeText", text="Short text.", page_number=1),
        ]

        chunks = chunker.chunk(elements, source_filename="doc.txt")

        assert len(chunks) == 1
        assert chunks[0].metadata["chunk_type"] == "text"

    def test_page_number_preserved_in_metadata(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="NarrativeText", text="Page 3 content.", page_number=3),
        ]

        chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert chunks[0].metadata["page_number"] == 3

    def test_source_in_all_chunk_metadata(self):
        from knowledge_base import SmartChunker, DocumentElement

        chunker = SmartChunker(max_chunk_size=100)
        elements = [
            DocumentElement(type="NarrativeText", text="X. " * 50, page_number=1),
        ]

        chunks = chunker.chunk(elements, source_filename="important.pdf")

        for chunk in chunks:
            assert chunk.metadata["source"] == "important.pdf"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_knowledge_base.py::TestSmartChunker -v`

Expected: FAIL — `ImportError: cannot import name 'SmartChunker'`.

- [ ] **Step 3: Implement SmartChunker and Chunk in knowledge_base.py**

Add the `Chunk` dataclass and `SmartChunker` class after the `DocumentParser` class:

```python
@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


class SmartChunker(object):
    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 100):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
            separators=config_data.separators,
            length_function=len,
        )

    def chunk(self, elements: List[DocumentElement], source_filename: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        pending_title: Optional[str] = None

        for elem in elements:
            text = (elem.text or "").strip()
            if not text:
                continue

            if elem.type == "Table":
                # If there's a pending title, prepend it
                if pending_title:
                    text = pending_title + "\n" + text
                    pending_title = None

                markdown_text = self._table_to_markdown(elem)
                base_meta = {
                    "chunk_type": "table",
                    "page_number": elem.page_number,
                    "source": source_filename,
                }
                chunks.append(Chunk(text=markdown_text, metadata=base_meta))
                continue

            if elem.type == "Title":
                if len(text) >= 50:
                    base_meta = {
                        "chunk_type": "title",
                        "page_number": elem.page_number,
                        "source": source_filename,
                    }
                    chunks.append(Chunk(text=text, metadata=base_meta))
                else:
                    pending_title = text
                continue

            # NarrativeText / text elements
            if pending_title:
                text = pending_title + "\n" + text
                pending_title = None

            if len(text) > self.max_chunk_size:
                split_texts = self._splitter.split_text(text)
                for split_part in split_texts:
                    chunks.append(Chunk(
                        text=split_part,
                        metadata={
                            "chunk_type": "text",
                            "page_number": elem.page_number,
                            "source": source_filename,
                        }
                    ))
            else:
                chunks.append(Chunk(
                    text=text,
                    metadata={
                        "chunk_type": "text",
                        "page_number": elem.page_number,
                        "source": source_filename,
                    }
                ))

        # Flush any dangling title as standalone
        if pending_title:
            chunks.append(Chunk(
                text=pending_title,
                metadata={"chunk_type": "title", "page_number": 1, "source": source_filename},
            ))

        return chunks

    def _table_to_markdown(self, elem: DocumentElement) -> str:
        import pandas as pd
        import io

        html = elem.metadata.get("text_as_html")
        if html:
            try:
                dfs = pd.read_html(io.StringIO(html))
                if dfs:
                    return dfs[0].to_markdown(index=False)
            except Exception:
                pass

        return elem.text
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_knowledge_base.py::TestSmartChunker -v`

Expected: All 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: add SmartChunker with table Markdown conversion"
```

---

### Task 6: Replace upload_by_str with upload_by_file

**Files:**
- Modify: `knowledge_base.py`
- Modify: `tests/test_knowledge_base.py`

- [ ] **Step 1: Add tests for upload_by_file**

Append to `tests/test_knowledge_base.py`:

```python
class TestKnowledgeBaseService:
    @patch("knowledge_base.Chroma")
    def test_upload_by_file_parses_and_stores(self, mock_chroma):
        from knowledge_base import KnowledgeBaseService

        mock_instance = MagicMock()
        mock_chroma.return_value = mock_instance

        service = KnowledgeBaseService()
        service.chroma = mock_instance

        txt_content = "Hello, this is a test document content."
        result = service.upload_by_file(txt_content.encode("utf-8"), "test.txt")

        assert "Success" in result
        mock_instance.add_texts.assert_called_once()

        # Verify metadata on stored chunks
        args, kwargs = mock_instance.add_texts.call_args
        stored_texts = args[0]
        stored_metadatas = kwargs.get("metadatas") or args[1] if len(args) > 1 else []

        assert len(stored_texts) > 0
        assert isinstance(stored_texts[0], str)
        assert stored_metadatas[0]["source"] == "test.txt"
        assert "chunk_type" in stored_metadatas[0]
        assert "create_time" in stored_metadatas[0]
        assert stored_metadatas[0]["operator"] == "客户"

    @patch("knowledge_base.Chroma")
    def test_upload_by_file_dedup_same_md5(self, mock_chroma):
        from knowledge_base import KnowledgeBaseService

        mock_instance = MagicMock()
        mock_chroma.return_value = mock_instance

        service = KnowledgeBaseService()
        service.chroma = mock_instance

        content = b"duplicate content"
        result1 = service.upload_by_file(content, "file1.txt")
        result2 = service.upload_by_file(content, "file2.txt")

        assert "Success" in result1
        assert "Repeat" in result2
        # add_texts should only be called once
        assert mock_instance.add_texts.call_count == 1

    @patch("knowledge_base.Chroma")
    def test_upload_by_file_empty_content(self, mock_chroma):
        from knowledge_base import KnowledgeBaseService

        mock_instance = MagicMock()
        mock_chroma.return_value = mock_instance

        service = KnowledgeBaseService()
        service.chroma = mock_instance

        result = service.upload_by_file(b"", "empty.txt")

        mock_instance.add_texts.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_knowledge_base.py::TestKnowledgeBaseService -v`

Expected: FAIL — `KnowledgeBaseService` has no `upload_by_file`.

- [ ] **Step 3: Refactor KnowledgeBaseService**

Replace the existing `KnowledgeBaseService` class in `knowledge_base.py`. Keep the `__init__` and replace `upload_by_str` with the code below, and add the parser and chunker initialization to `__init__`:

```python
class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config_data.persist_directory, exist_ok=True)

        self.chroma = Chroma(
            collection_name=config_data.collection_name,
            embedding_function=DashScopeEmbeddings(
                model=config_data.embedding_model_name,
                dashscope_api_key=config_data.dashscope_api_key,
            ),
            persist_directory=config_data.persist_directory,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config_data.chunk_size,
            chunk_overlap=config_data.chunk_overlap,
            separators=config_data.separators,
            length_function=len,
        )
        self.parser = DocumentParser()
        self.chunker = SmartChunker(
            max_chunk_size=config_data.max_spliter_char_number,
            chunk_overlap=config_data.chunk_overlap,
        )

    def upload_by_file(self, file_bytes: bytes, filename: str) -> str:
        """将传入的文件字节，解析后向量化，存入向量数据库"""
        if not file_bytes:
            return "[Error] 文件内容为空"

        md5_hex = get_string_md5(file_bytes)
        if check_md5(md5_hex):
            return "[Repeat] 内容已存在知识库"

        elements = self.parser.parse(file_bytes, filename)
        if not elements:
            return "[Error] 无法从文件中提取内容"

        chunks = self.chunker.chunk(elements, source_filename=filename)
        if not chunks:
            return "[Error] 未能从文件生成内容块"

        chunk_texts = [c.text for c in chunks]
        metadatas = []
        for c in chunks:
            meta = dict(c.metadata)
            meta["create_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            meta["operator"] = "客户"
            metadatas.append(meta)

        self.chroma.add_texts(chunk_texts, metadatas=metadatas)
        save_md5(md5_hex)
        return "[Success] 内容已经成功载入向量库"
```

Also update the `__main__` block at the bottom of `knowledge_base.py`:

```python
if __name__ == '__main__':
    service = KnowledgeBaseService()
    r = service.upload_by_file("流星划过夜空".encode("utf-8"), "testfile.txt")
    print(r)
```

Note: remove the unused `self.splitter` from `__init__` since `SmartChunker` now owns its own splitter. Keep it if other code references it... actually, looking at the original code, `self.spliter` was used in `upload_by_str` which is being replaced. No other code references it. Remove it.

Wait — keep it for backward compatibility but mark it. No, the user said "直接改造" — remove the old splitter reference from `__init__`.

- [ ] **Step 4: Run all tests**

Run: `pytest tests/test_knowledge_base.py -v`

Expected: All tests PASS (19 total).

- [ ] **Step 5: Commit**

```bash
git add knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: replace upload_by_str with upload_by_file
```

---

### Task 7: Update upload UI

**Files:**
- Modify: `app_upload.py`

- [ ] **Step 1: Update app_upload.py**

Replace the existing `app_upload.py` content:

```python
"""
基于Streamlit完成WEB网页上传服务
支持多格式文件：PDF、DOCX、PPTX、XLSX、MD、TXT、图片
"""
import streamlit as st
import time
import config_data

from knowledge_base import KnowledgeBaseService


st.title("知识库更新服务")

uploader_file = st.file_uploader(
    "请上传文件 (支持 PDF/DOCX/PPTX/XLSX/MD/TXT/图片)",
    type=config_data.allowed_file_types,
    accept_multiple_files=False,
)

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if uploader_file is not None:
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size / 1024
    st.subheader(f"文件名: {file_name}")
    st.write(f"格式: {file_type}  |  大小: {file_size:.2f} KB")

    with st.spinner("载入知识库中..."):
        time.sleep(1)
        file_bytes = uploader_file.getvalue()
        result = st.session_state["service"].upload_by_file(file_bytes, file_name)
        st.write(result)
```

Key changes from original:
- `type=['txt']` → `type=config_data.allowed_file_types`
- Prompt text updated to reflect multi-format support
- `getvalue().decode("utf-8")` → `getvalue()` (raw bytes)
- `upload_by_str(text, file_name)` → `upload_by_file(file_bytes, file_name)`

- [ ] **Step 2: Commit**

```bash
git add app_upload.py
git commit -m "feat: update upload UI for multi-format support"
```

---

### Task 8: End-to-end smoke test

**Files:**
- Modify: `tests/test_knowledge_base.py`

- [ ] **Step 1: Add integration test**

Append to `tests/test_knowledge_base.py`:

```python
class TestEndToEnd:
    @patch("knowledge_base.Chroma")
    def test_full_pipeline_txt_file(self, mock_chroma):
        """Smoke test: TXT upload goes through parse → chunk → store."""
        from knowledge_base import KnowledgeBaseService

        mock_instance = MagicMock()
        mock_chroma.return_value = mock_instance

        service = KnowledgeBaseService()
        service.chroma = mock_instance

        content = "第一章 概述。\n\n这是一段测试文本。它包含多个句子。" * 20
        result = service.upload_by_file(content.encode("utf-8"), "document.txt")

        assert "Success" in result
        mock_instance.add_texts.assert_called_once()

    @patch("knowledge_base.Chroma")
    @patch("knowledge_base.partition")
    def test_full_pipeline_docx_with_table(self, mock_partition, mock_chroma):
        """Smoke test: DOCX with table element flows through correctly."""
        from knowledge_base import KnowledgeBaseService

        mock_instance = MagicMock()
        mock_chroma.return_value = mock_instance

        mock_elem_title = MagicMock()
        mock_elem_title.category = "Title"
        mock_elem_title.text = "财务报表"
        mock_elem_title.to_dict.return_value = {"type": "Title", "text": "财务报表"}
        mock_elem_title.metadata.page_number = 1
        mock_elem_title.metadata.text_as_html = None

        mock_elem_table = MagicMock()
        mock_elem_table.category = "Table"
        mock_elem_table.text = "项目\t金额\n收入\t1000"
        mock_elem_table.to_dict.return_value = {"type": "Table", "text": "项目\t金额\n收入\t1000"}
        mock_elem_table.metadata.page_number = 1
        mock_elem_table.metadata.text_as_html = (
            "<table><thead><tr><th>项目</th><th>金额</th></tr></thead>"
            "<tbody><tr><td>收入</td><td>1000</td></tr></tbody></table>"
        )

        mock_partition.return_value = [mock_elem_title, mock_elem_table]

        service = KnowledgeBaseService()
        service.chroma = mock_instance

        result = service.upload_by_file(b"PK fake docx file", "report.docx")

        assert "Success" in result
        mock_instance.add_texts.assert_called_once()

        # First chunk should be the table
        args, kwargs = mock_instance.add_texts.call_args
        stored_metadatas = kwargs.get("metadatas") or args[1]
        assert len(stored_metadatas) >= 1
        table_chunk = stored_metadatas[0]
        assert table_chunk["chunk_type"] == "table"
        assert table_chunk["source"] == "report.docx"
```

- [ ] **Step 2: Run end-to-end tests**

Run: `pytest tests/test_knowledge_base.py::TestEndToEnd -v`

Expected: 2 tests PASS.

- [ ] **Step 3: Run the full test suite**

Run: `pytest tests/ -v`

Expected: All 21 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/test_knowledge_base.py
git commit -m "test: add end-to-end pipeline smoke tests"
```

---

### Final Verification

- [ ] Run `pytest tests/ -v` and confirm all 21 tests pass
- [ ] Run `python -c "from knowledge_base import KnowledgeBaseService; print('Import OK')"`
- [ ] Run `python -c "from ocr_service import AliyunOCRService; print('Import OK')"`
