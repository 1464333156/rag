"""动态权重 RRF 融合检索器。

替代 LangChain 的 EnsembleRetriever，支持 per-query 权重，
通过 QueryAnalyzer 自动计算 BM25 权重，或接受显式传入权重。
"""

from typing import List, Optional, Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class DynamicHybridRetriever(BaseRetriever):
    """混合检索器：向量检索 + BM25 关键词检索，动态权重 RRF 融合。

    与 LangChain EnsembleRetriever 的差异：
    - EnsembleRetriever.weights 是构造时固定值
    - DynamicHybridRetriever 在每次 invoke 时可动态决定权重
    """

    vector_retriever: Any
    bm25_retriever: Any
    query_analyzer: Any
    k: int = 60
    fetch_k: int = 20

    def __init__(
        self,
        vector_retriever,
        bm25_retriever,
        query_analyzer,
        k: int = 60,
        fetch_k: int = 20,
    ):
        super().__init__(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            query_analyzer=query_analyzer,
            k=k,
            fetch_k=fetch_k,
        )

    def _get_relevant_documents(
        self, query: str, *, weights: Optional[List[float]] = None
    ) -> List[Document]:
        # Step 1: 确定权重
        if weights is not None:
            vector_weight, bm25_weight = weights[0], weights[1]
        else:
            bm25_weight = self.query_analyzer.analyze(query)
            vector_weight = 1.0 - bm25_weight

        # Step 2: 两路检索
        if hasattr(self.bm25_retriever, 'k'):
            self.bm25_retriever.k = self.fetch_k

        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # Step 3: 加权 RRF 融合
        return self._rrf_fusion(
            vector_docs, bm25_docs,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            k=self.k,
            top_k=self.fetch_k,
        )

    @staticmethod
    def _rrf_fusion(
        vector_docs: List[Document],
        bm25_docs: List[Document],
        vector_weight: float,
        bm25_weight: float,
        k: int = 60,
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """加权 RRF 融合算法。

        score(d) = vw / (k + rank_vec(d)) + bw / (k + rank_bm25(d))
        若文档只在某一侧出现，另一侧得分贡献为 0。
        """
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(vector_docs, start=1):
            key = doc.page_content
            scores[key] = vector_weight / (k + rank)
            doc_map[key] = doc

        for rank, doc in enumerate(bm25_docs, start=1):
            key = doc.page_content
            contribution = bm25_weight / (k + rank)
            if key in scores:
                scores[key] += contribution
            else:
                scores[key] = contribution
                doc_map[key] = doc

        sorted_keys = sorted(scores, key=scores.get, reverse=True)
        if top_k is not None:
            sorted_keys = sorted_keys[:top_k]

        return [doc_map[key] for key in sorted_keys]
