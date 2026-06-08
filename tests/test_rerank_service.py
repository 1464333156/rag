"""Tests for RerankService."""
import pytest


class TestRerankService:
    """DashScope Rerank service tests."""

    def test_init_with_api_key(self):
        from rerank_service import RerankService
        service = RerankService(api_key="sk-test")
        assert service.api_key == "sk-test"
        assert service.model == "gte-rerank"

    def test_init_with_custom_model(self):
        from rerank_service import RerankService
        service = RerankService(api_key="sk-test", model="custom-rerank")
        assert service.model == "custom-rerank"

    def test_rerank_returns_top_n(self, monkeypatch):
        import rerank_service

        Item = type("Item", (), {})
        fake_items = [
            Item(),
            Item(),
        ]
        fake_items[0].index = 0
        fake_items[0].relevance_score = 0.9
        fake_items[0].document = {"text": "doc1"}
        fake_items[1].index = 2
        fake_items[1].relevance_score = 0.8
        fake_items[1].document = {"text": "doc3"}

        class FakeOutput:
            pass

        class FakeResult:
            status_code = 200
            output = FakeOutput()
            output.results = fake_items

        def fake_call(model, query, documents, top_n, return_documents):
            return FakeResult()

        monkeypatch.setattr(rerank_service.dashscope, "TextReRank", type("obj", (), {
            "call": staticmethod(fake_call)
        })())

        service = rerank_service.RerankService(api_key="sk-test")
        docs = ["doc1 text", "doc2 text", "doc3 text"]
        result = service.rerank("test query", docs, top_n=2)
        assert len(result) <= 2
        assert result[0]["relevance_score"] >= result[1]["relevance_score"]
        assert "text" in result[0]
        assert "index" in result[0]

    def test_rerank_empty_docs_returns_empty(self):
        from rerank_service import RerankService
        service = RerankService(api_key="sk-test")
        result = service.rerank("query", [], top_n=5)
        assert result == []

    def test_rerank_top_n_exceeds_docs_returns_all(self, monkeypatch):
        import rerank_service

        Item = type("Item", (), {})
        fake_item = Item()
        fake_item.index = 0
        fake_item.relevance_score = 0.7
        fake_item.document = {"text": "short doc"}

        class FakeOutput:
            pass

        class FakeResult:
            status_code = 200
            output = FakeOutput()
            output.results = [fake_item]

        def fake_call(model, query, documents, top_n, return_documents):
            return FakeResult()

        monkeypatch.setattr(rerank_service.dashscope, "TextReRank", type("obj", (), {
            "call": staticmethod(fake_call)
        })())

        service = rerank_service.RerankService(api_key="sk-test")
        result = service.rerank("query", ["short doc"], top_n=5)
        assert len(result) == 1
