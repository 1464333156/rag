import pytest
from unittest.mock import patch, MagicMock
from knowledge_base import DocumentParser, DocumentElement, SmartChunker, Chunk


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

        long_text = "This is a substantial document with enough content to avoid the OCR fallback threshold. " * 4
        mock_elements = [
            DocumentElement(type="Title", text="Report Title", page_number=1),
            DocumentElement(type="NarrativeText", text=long_text, page_number=1),
        ]

        with patch.object(parser, "_parse_with_unstructured") as mock_method:
            mock_method.return_value = mock_elements
            elements = parser.parse(b"%PDF-1.4 fake pdf", "report.pdf")

            assert len(elements) == 2
            assert elements[0].type == "Title"
            assert elements[0].text == "Report Title"
            assert elements[1].type == "NarrativeText"
            assert elements[1].page_number == 1

    def test_parse_docx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            DocumentElement(type="NarrativeText", text="Word content.", page_number=1),
        ]

        with patch.object(parser, "_parse_office_native") as mock_method:
            mock_method.return_value = mock_elements
            elements = parser.parse(b"PK fake docx", "contract.docx")

            assert len(elements) == 1
            assert elements[0].type == "NarrativeText"
            mock_method.assert_called_once()

    def test_parse_pptx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            DocumentElement(type="Title", text="Slide 1 Title"),
            DocumentElement(type="NarrativeText", text="Bullet point"),
        ]

        with patch.object(parser, "_parse_office_native") as mock_method:
            mock_method.return_value = mock_elements
            elements = parser.parse(b"PPTX binary", "slides.pptx")

            assert len(elements) == 2

    def test_parse_xlsx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            DocumentElement(type="Table", text="A\tB\n1\t2", page_number=1),
        ]

        with patch.object(parser, "_parse_office_native") as mock_method:
            mock_method.return_value = mock_elements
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

        with patch.object(parser, "_parse_with_unstructured") as mock_unstructured:
            mock_unstructured.return_value = []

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


class TestSmartChunker:
    def test_table_element_converts_to_markdown_and_stays_intact(self):
        chunker = SmartChunker(max_chunk_size=1000)

        table_html = (
            "<table><thead><tr><th>Name</th><th>Qty</th></tr></thead>"
            "<tbody><tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></tbody></table>"
        )
        elem = DocumentElement(
            type="Table",
            text="Name\tQty\nA\t10\nB\t20",
            page_number=1,
            metadata={"is_table": True, "text_as_html": table_html},
        )

        parent_chunks, child_chunks = chunker.chunk([elem], source_filename="data.xlsx")

        assert len(child_chunks) == 1
        assert child_chunks[0].metadata["chunk_type"] == "text"
        assert child_chunks[0].metadata["parent_id"] is not None
        assert "Name" in child_chunks[0].text
        assert "Qty" in child_chunks[0].text
        assert "10" in child_chunks[0].text
        assert "20" in child_chunks[0].text

    def test_title_short_merged_into_next_text(self):
        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="Title", text="Short title", page_number=1),
            DocumentElement(type="NarrativeText", text="Content follows the title.", page_number=1),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert len(child_chunks) == 1
        assert "Short title" in child_chunks[0].text
        assert "Content follows the title" in child_chunks[0].text

    def test_long_title_becomes_standalone_chunk(self):
        chunker = SmartChunker(max_chunk_size=1000)
        long_title = "This is a very long title that exceeds fifty characters total" * 2
        elements = [
            DocumentElement(type="Title", text=long_title, page_number=1),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert len(child_chunks) == 1
        assert child_chunks[0].metadata["chunk_type"] == "text"

    def test_text_oversized_gets_split(self):
        chunker = SmartChunker(max_chunk_size=100)

        long_text = "Each sentence is here. " * 20
        elements = [
            DocumentElement(type="NarrativeText", text=long_text, page_number=1),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="doc.txt")

        assert len(child_chunks) > 1

    def test_text_under_limit_not_split(self):
        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="NarrativeText", text="Short text.", page_number=1),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="doc.txt")

        assert len(child_chunks) == 1
        assert child_chunks[0].metadata["chunk_type"] == "text"

    def test_page_number_preserved_in_metadata(self):
        chunker = SmartChunker(max_chunk_size=1000)
        elements = [
            DocumentElement(type="NarrativeText", text="Page 3 content.", page_number=3),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="report.pdf")

        assert child_chunks[0].metadata["page_number"] == 3

    def test_source_in_all_chunk_metadata(self):
        chunker = SmartChunker(max_chunk_size=100)
        elements = [
            DocumentElement(type="NarrativeText", text="X. " * 50, page_number=1),
        ]

        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="important.pdf")

        for chunk in child_chunks:
            assert chunk.metadata["source"] == "important.pdf"


class TestKnowledgeBaseService:
    @patch("knowledge_base.check_md5")
    @patch("knowledge_base.save_md5")
    @patch("knowledge_base.Chroma")
    def test_upload_by_file_parses_and_stores(self, mock_chroma, mock_save_md5, mock_check_md5):
        from knowledge_base import KnowledgeBaseService

        mock_check_md5.return_value = False

        mock_child = MagicMock()
        mock_parent = MagicMock()
        mock_chroma.side_effect = [mock_child, mock_parent]

        service = KnowledgeBaseService()
        service.chroma = mock_child
        service.parent_chroma = mock_parent

        txt_content = "Hello, this is a test document content."
        result = service.upload_by_file(txt_content.encode("utf-8"), "test.txt")

        assert "Success" in result
        mock_child.add_texts.assert_called_once()
        mock_parent.add_texts.assert_called_once()

        args, kwargs = mock_child.add_texts.call_args
        stored_metadatas = kwargs.get("metadatas") or (args[1] if len(args) > 1 else [])
        assert len(stored_metadatas) > 0
        assert stored_metadatas[0]["source"] == "test.txt"
        assert "chunk_type" in stored_metadatas[0]
        assert "create_time" in stored_metadatas[0]
        assert stored_metadatas[0]["operator"] == "客户"

    @patch("knowledge_base.save_md5")
    @patch("knowledge_base.check_md5")
    @patch("knowledge_base.Chroma")
    def test_upload_by_file_dedup_same_md5(self, mock_chroma, mock_check_md5, mock_save_md5):
        from knowledge_base import KnowledgeBaseService

        mock_check_md5.side_effect = [False, True]

        mock_child = MagicMock()
        mock_parent = MagicMock()
        mock_chroma.side_effect = [mock_child, mock_parent, mock_child, mock_parent]

        service = KnowledgeBaseService()
        service.chroma = mock_child
        service.parent_chroma = mock_parent

        content = b"duplicate content"
        result1 = service.upload_by_file(content, "file1.txt")
        result2 = service.upload_by_file(content, "file2.txt")

        assert "Success" in result1
        assert "Repeat" in result2
        assert mock_child.add_texts.call_count == 1

    @patch("knowledge_base.Chroma")
    def test_upload_by_file_empty_content(self, mock_chroma):
        from knowledge_base import KnowledgeBaseService

        mock_child = MagicMock()
        mock_parent = MagicMock()
        mock_chroma.side_effect = [mock_child, mock_parent]

        service = KnowledgeBaseService()
        service.chroma = mock_child
        service.parent_chroma = mock_parent

        result = service.upload_by_file(b"", "empty.txt")
        mock_child.add_texts.assert_not_called()


class TestEndToEnd:
    @patch("knowledge_base.save_md5")
    @patch("knowledge_base.check_md5")
    @patch("knowledge_base.Chroma")
    def test_full_pipeline_txt_file(self, mock_chroma, mock_check_md5, mock_save_md5):
        from knowledge_base import KnowledgeBaseService

        mock_check_md5.return_value = False

        mock_child = MagicMock()
        mock_parent = MagicMock()
        mock_chroma.side_effect = [mock_child, mock_parent]

        service = KnowledgeBaseService()
        service.chroma = mock_child
        service.parent_chroma = mock_parent

        content = "第一章 概述。\n\n这是一段测试文本。它包含多个句子。" * 20
        result = service.upload_by_file(content.encode("utf-8"), "document.txt")

        assert "Success" in result
        mock_child.add_texts.assert_called_once()
        mock_parent.add_texts.assert_called_once()

    @patch("knowledge_base.save_md5")
    @patch("knowledge_base.check_md5")
    @patch("knowledge_base.Chroma")
    def test_full_pipeline_docx_with_table(self, mock_chroma, mock_check_md5, mock_save_md5):
        from knowledge_base import KnowledgeBaseService

        mock_check_md5.return_value = False

        mock_child = MagicMock()
        mock_parent = MagicMock()
        mock_chroma.side_effect = [mock_child, mock_parent]

        service = KnowledgeBaseService()
        service.chroma = mock_child
        service.parent_chroma = mock_parent

        mock_elements = [
            DocumentElement(type="Title", text="财务报表", page_number=1),
            DocumentElement(
                type="Table",
                text="项目\t金额\n收入\t1000",
                page_number=1,
                metadata={
                    "is_table": True,
                    "text_as_html": (
                        "<table><thead><tr><th>项目</th><th>金额</th></tr></thead>"
                        "<tbody><tr><td>收入</td><td>1000</td></tr></tbody></table>"
                    ),
                },
            ),
        ]

        with patch.object(service.parser, "_parse_office_native") as mock_parse:
            mock_parse.return_value = mock_elements

            result = service.upload_by_file(b"PK fake docx file", "report.docx")

        assert "Success" in result
        mock_child.add_texts.assert_called_once()
        mock_parent.add_texts.assert_called_once()

        args, kwargs = mock_child.add_texts.call_args
        stored_metadatas = kwargs.get("metadatas") or (args[1] if len(args) > 1 else [])
        assert len(stored_metadatas) >= 1
        assert stored_metadatas[0]["source"] == "report.docx"


class TestParentChildChunking:
    """Parent-Child Chunking tests."""

    def test_chunk_returns_tuple_of_parent_and_child(self):
        chunker = SmartChunker(
            max_chunk_size=500, chunk_overlap=100,
            parent_chunk_size=2000, parent_chunk_overlap=200
        )
        elements = [DocumentElement(type="NarrativeText", text="A" * 3000)]
        result = chunker.chunk(elements, source_filename="test.txt")
        assert isinstance(result, tuple), "chunk() should return a tuple"
        assert len(result) == 2, "chunk() should return (parent_chunks, child_chunks)"
        parent_chunks, child_chunks = result
        assert len(parent_chunks) >= 1, "should have at least 1 parent chunk"
        assert len(child_chunks) >= len(parent_chunks), "children should be >= parents"

    def test_child_chunks_have_parent_id(self):
        chunker = SmartChunker(
            max_chunk_size=500, chunk_overlap=100,
            parent_chunk_size=2000, parent_chunk_overlap=200
        )
        elements = [DocumentElement(type="NarrativeText", text="B" * 2500)]
        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="test.txt")
        for child in child_chunks:
            assert "parent_id" in child.metadata, "each child must have parent_id"
            parent_id = child.metadata["parent_id"]
            matching_parents = [p for p in parent_chunks
                                if p.metadata.get("parent_id") == parent_id]
            assert len(matching_parents) == 1, f"child parent_id '{parent_id}' must match exactly 1 parent"

    def test_parent_chunks_are_larger_than_children(self):
        chunker = SmartChunker(
            max_chunk_size=400, chunk_overlap=50,
            parent_chunk_size=1500, parent_chunk_overlap=100
        )
        elements = [DocumentElement(type="NarrativeText", text="C" * 3000)]
        parent_chunks, child_chunks = chunker.chunk(elements, source_filename="test.txt")
        for child in child_chunks:
            assert len(child.text) <= 600, f"child text should be small, got {len(child.text)}"
        max_child_len = max(len(c.text) for c in child_chunks)
        max_parent_len = max(len(p.text) for p in parent_chunks)
        assert max_parent_len >= max_child_len, "parent chunks should be at least as large as children"


class TestDualCollections:
    """Parent + Child dual Chroma collection tests."""

    def test_knowledge_base_has_two_collections(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "dashscope_api_key", "sk-test")
        monkeypatch.setattr(config, "collection_name", "test_rag")
        monkeypatch.setattr(config, "embedding_model_name", "text-embedding-v4")
        from knowledge_base import KnowledgeBaseService
        with patch("knowledge_base.Chroma") as mock_chroma:
            mock_instance = MagicMock()
            mock_instance._collection_name = "test_rag"
            mock_chroma.side_effect = lambda **kwargs: MagicMock(
                _collection_name=kwargs.get("collection_name", "")
            )
            service = KnowledgeBaseService()
            assert service.chroma is not None
            assert service.parent_chroma is not None

    def test_upload_stores_parent_and_child_chunks(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "dashscope_api_key", "sk-test")
        monkeypatch.setattr(config, "collection_name", "test_rag")
        monkeypatch.setattr(config, "md5_path", str(tmp_path / "md5.txt"))
        monkeypatch.setattr(config, "embedding_model_name", "text-embedding-v4")
        from knowledge_base import KnowledgeBaseService
        with patch("knowledge_base.Chroma") as mock_chroma, \
             patch("knowledge_base.check_md5") as mock_check, \
             patch("knowledge_base.save_md5"):
            mock_check.return_value = False
            child_instance = MagicMock()
            parent_instance = MagicMock()
            mock_chroma.side_effect = [child_instance, parent_instance]

            service = KnowledgeBaseService()
            service.chroma = child_instance
            service.parent_chroma = parent_instance

            text = "这是测试文档内容。" * 100
            result = service.upload_by_file(text.encode("utf-8"), "test.txt")
            assert "Success" in result
            child_instance.add_texts.assert_called_once()
            parent_instance.add_texts.assert_called_once()


class TestRegression:
    """Regression tests that run through real code paths (no mocking of parsers)."""

    def test_real_docx_parses_without_crash(self):
        """Verify that .docx files parse via python-docx without segfault."""
        import os
        parser = DocumentParser()

        docx_path = r"F:\cc\KnowledgeBase-RAG-LLM-System\assets\1.docx"
        if not os.path.exists(docx_path):
            pytest.skip("Test file not available")

        with open(docx_path, "rb") as f:
            file_bytes = f.read()

        elements = parser.parse(file_bytes, "1.docx")
        assert len(elements) > 0
        for e in elements:
            assert e.text is not None
            assert e.type in ("NarrativeText", "Title", "Table")
