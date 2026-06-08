import pytest
from unittest.mock import patch, MagicMock
from knowledge_base import DocumentParser, DocumentElement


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

        with patch.object(parser, "_parse_with_unstructured") as mock_method:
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

        with patch.object(parser, "_parse_with_unstructured") as mock_method:
            mock_method.return_value = mock_elements
            elements = parser.parse(b"PPTX binary", "slides.pptx")

            assert len(elements) == 2

    def test_parse_xlsx_via_unstructured(self):
        parser = DocumentParser()

        mock_elements = [
            DocumentElement(type="Table", text="A\tB\n1\t2", page_number=1),
        ]

        with patch.object(parser, "_parse_with_unstructured") as mock_method:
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
