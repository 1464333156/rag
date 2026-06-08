from __future__ import annotations
import os
import pickle

from langchain_chroma import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
import config_data as config


class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

        self._bm25_retriever = None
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
                    self._bm25_retriever = BM25Retriever.from_texts(corpus)
            except Exception:
                self._bm25_retriever = None

    def _save_bm25(self, corpus):
        os.makedirs(os.path.dirname(self._bm25_path), exist_ok=True)
        with open(self._bm25_path, "wb") as f:
            pickle.dump(corpus, f)

    def _rebuild_bm25(self):
        results = self.vector_store.get()
        all_texts = results.get("documents", []) or []
        if all_texts:
            self._bm25_retriever = BM25Retriever.from_texts(all_texts)
            self._save_bm25(all_texts)
        else:
            self._bm25_retriever = None

    def add_texts(self, texts, metadatas=None):
        self.vector_store.add_texts(texts, metadatas=metadatas)
        self._rebuild_bm25()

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


if __name__ == '__main__':
    from langchain_community.embeddings import DashScopeEmbeddings
    retriever = VectorStoreService(
        DashScopeEmbeddings(model="text-embedding-v4")
    ).get_retriever()
    res = retriever.invoke("我的身高180，尺码推荐")
    print(res)
