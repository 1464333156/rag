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
