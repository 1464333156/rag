"""Tests for VectorStoreService with BM25 + Hybrid retrieval."""
import pytest
import os


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[0.1] * 128 for _ in texts]
    def embed_query(self, text):
        return [0.1] * 128


class TestHybridRetrieval:
    """BM25 + Vector hybrid retrieval tests."""

    def test_add_texts_stores_in_chroma_and_bm25(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "collection_name", "test_hybrid")

        from vector_stores import VectorStoreService
        service = VectorStoreService(embedding=FakeEmbeddings())
        service.add_texts(
            ["doc one content", "doc two content", "doc three content"],
            metadatas=[{"id": "1"}, {"id": "2"}, {"id": "3"}],
        )

        results = service.vector_store.get()
        assert len(results["documents"]) == 3
        assert service._bm25_retriever is not None

    def test_get_hybrid_retriever_returns_ensemble(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "collection_name", "test_hybrid")
        monkeypatch.setattr(config, "hybrid_retrieval_k", 20)
        monkeypatch.setattr(config, "bm25_weight", 0.5)

        from vector_stores import VectorStoreService
        from langchain.retrievers import EnsembleRetriever

        service = VectorStoreService(embedding=FakeEmbeddings())
        service.add_texts(["doc A", "doc B", "doc C", "doc D"])
        retriever = service.get_hybrid_retriever()
        assert isinstance(retriever, EnsembleRetriever)

    def test_fallback_to_vector_when_no_bm25(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "collection_name", "test_hybrid_empty")
        monkeypatch.setattr(config, "hybrid_retrieval_k", 5)
        monkeypatch.setattr(config, "similarity_threshold", 3)

        from vector_stores import VectorStoreService
        service = VectorStoreService(embedding=FakeEmbeddings())
        retriever = service.get_hybrid_retriever()
        assert retriever is not None

    def test_bm25_index_persisted(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "collection_name", "test_hybrid")

        from vector_stores import VectorStoreService
        service = VectorStoreService(embedding=FakeEmbeddings())
        service.add_texts(["persist test one", "persist test two"])

        bm25_path = os.path.join(str(tmp_path), "bm25_index.pkl")
        assert os.path.exists(bm25_path), "BM25 index file should exist"

        service2 = VectorStoreService(embedding=FakeEmbeddings())
        assert service2._bm25_retriever is not None, "BM25 should be loaded from pickle"

    def test_get_retriever_still_works(self, tmp_path, monkeypatch):
        import config_data as config
        monkeypatch.setattr(config, "persist_directory", str(tmp_path))
        monkeypatch.setattr(config, "collection_name", "test_hybrid")
        monkeypatch.setattr(config, "similarity_threshold", 3)

        from vector_stores import VectorStoreService
        service = VectorStoreService(embedding=FakeEmbeddings())
        retriever = service.get_retriever()
        assert retriever is not None
