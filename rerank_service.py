from __future__ import annotations
from typing import List
import dashscope
import config_data as config


class RerankService:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or config.dashscope_api_key
        self.model = model or config.rerank_model
        dashscope.api_key = self.api_key

    def rerank(self, query: str, documents: List[str], top_n: int = None) -> List[dict]:
        if not documents:
            return []

        if top_n is None:
            top_n = config.rerank_top_k

        top_n = min(top_n, len(documents))

        result = dashscope.TextReRank.call(
            model=self.model,
            query=query,
            documents=documents,
            top_n=top_n,
            return_documents=True,
        )

        if result.status_code != 200:
            return []

        ranked = []
        for item in result.output.results:
            ranked.append({
                "text": item.document.get("text", ""),
                "index": item.index,
                "relevance_score": item.relevance_score,
            })

        return ranked
