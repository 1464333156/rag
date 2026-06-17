from __future__ import annotations
import os
import pickle

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from rank_bm25 import BM25Okapi
from src import config


class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

        self._bm25_retriever = None
        self._bm25_corpus = []
        self._tokenized_corpus = []
        self._load_bm25()

    @property
    def _bm25_path(self):
        return os.path.join(config.persist_directory, "bm25_index.pkl")

    def _load_bm25(self):
        if os.path.exists(self._bm25_path):
            try:
                with open(self._bm25_path, "rb") as f:
                    corpus = pickle.load(f)
                if corpus:
                    self._bm25_corpus = corpus
                    self._tokenized_corpus = [t.split() for t in corpus]
                    bm25 = BM25Okapi(self._tokenized_corpus)
                    docs = [Document(page_content=t) for t in corpus]
                    self._bm25_retriever = BM25Retriever(
                        vectorizer=bm25, docs=docs
                    )
            except Exception:
                self._bm25_retriever = None
                self._bm25_corpus = []
                self._tokenized_corpus = []

    def _save_bm25(self, corpus):
        os.makedirs(os.path.dirname(self._bm25_path), exist_ok=True)
        with open(self._bm25_path, "wb") as f:
            pickle.dump(corpus, f)

    def _rebuild_bm25(self):
        if self._tokenized_corpus:
            bm25 = BM25Okapi(self._tokenized_corpus)
            docs = [Document(page_content=t) for t in self._bm25_corpus]
            self._bm25_retriever = BM25Retriever(
                vectorizer=bm25, docs=docs
            )
            self._save_bm25(self._bm25_corpus)
        else:
            self._bm25_retriever = None

    def add_texts(self, texts, metadatas=None, batch_size=10):
        """Add texts in batches (DashScope limit: 10 per call) and rebuild BM25."""
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size] if metadatas else None
            self.vector_store.add_texts(batch_texts, metadatas=batch_metadatas)
        self._bm25_corpus.extend(texts)
        self._tokenized_corpus.extend(t.split() for t in texts)
        self._rebuild_bm25()

    def get_chunk_count(self) -> int:
        """Return number of chunks using ChromaDB native count (no data load)."""
        return self.vector_store._collection.count()

    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_kwargs={"k": config.similarity_threshold}
        )

    def get_hybrid_retriever(self):
        if self._bm25_retriever is None:
            return self.get_retriever()

        vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": config.hybrid_retrieval_k}
        )
        self._bm25_retriever.k = config.hybrid_retrieval_k

        ensemble = EnsembleRetriever(
            retrievers=[vector_retriever, self._bm25_retriever],
            weights=[1 - config.bm25_weight, config.bm25_weight],
        )
        return ensemble

    def get_dynamic_hybrid_retriever(self):
        """返回动态权重混合检索器，per-query 自动计算 BM25 权重。"""
        if self._bm25_retriever is None:
            return self.get_retriever()

        from src.query_analyzer import QueryAnalyzer
        from src.dynamic_weight_retriever import DynamicHybridRetriever

        vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": config.hybrid_retrieval_k}
        )
        self._bm25_retriever.k = config.hybrid_retrieval_k

        analyzer = QueryAnalyzer(
            min_weight=config.bm25_weight_min,
            max_weight=config.bm25_weight_max,
        )

        return DynamicHybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=self._bm25_retriever,
            query_analyzer=analyzer,
            k=config.rrf_k,
            fetch_k=config.hybrid_retrieval_k,
        )


if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings
    retriever = VectorStoreService(
        DashScopeEmbeddings(model="text-embedding-v4")
    ).get_retriever()
    res = retriever.invoke("我的身高180，尺码推荐")
    print(res)
