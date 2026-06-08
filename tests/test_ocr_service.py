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
