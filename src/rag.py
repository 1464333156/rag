from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import List, Dict, Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from loguru import logger

from src import config
from src.history import get_history
from src.vector_stores import VectorStoreService
from src.rerank_service import RerankService
from src.sql_retriever import SqlRetriever
from src.query_analyzer import QueryAnalyzer


class RagService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(
                model=config.embedding_model_name,
                dashscope_api_key=config.dashscope_api_key,
            )
        )

        self.rerank_service = RerankService()

        self.query_analyzer = QueryAnalyzer()
        self.sql_retriever = SqlRetriever() if config.mysql_password else None

        self.parent_chroma = Chroma(
            collection_name=config.collection_name + "_parent",
            embedding_function=self.vector_service.embedding,
            persist_directory=config.persist_directory,
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system",
                 "你是「智服猫」——一个专业的电商智能客服助手。\n"
                 "你的服务范围包括：订单查询与取消、退款申请与进度追踪、支付方式与账单查询、"
                 "物流配送查询、修改收货地址、发票获取、账户管理、投诉与建议处理。\n"
                 "你还能实时查询平台运营数据，如订单总数、客户分布、热销品类、支付方式统计等。\n"
                 "规则：\n"
                 "1. 始终用中文回答，即使用户用英文提问。\n"
                 "2. 语气友好、专业、简洁，像真人客服一样。\n"
                 "3. 当用户问你是谁或能做什么时，简要介绍自己并列出主要服务。\n"
                 "4. 参考资料中有数据库结果时，自然转述，绝不要提SQL或技术细节。\n"
                 "5. 参考资料不足时，诚实告知当前无法解答，并提出替用户转人工或记录需求。\n"
                 "\n参考资料:\n{context}"),
                MessagesPlaceholder("history"),
                ("user", "{input}")
            ]
        )

        self.chat_model = ChatOpenAI(
            model=config.chat_model_name,
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            streaming=True,
        )

        self.chain = self._get_chain()

    # ── public retrieval API (used by api.py for source transparency) ──

    @lru_cache(maxsize=256)
    def _translate_via_llm(self, query: str) -> str:
        """Cached LLM translation — same Chinese query only translates once."""
        response = self.chat_model.invoke(
            f"Translate the following Chinese customer service question to English. "
            f"Output only the English translation, nothing else.\n\n"
            f"Chinese: {query}\n\nEnglish:"
        )
        return response.content.strip()

    def _translate_to_english(self, query: str) -> str:
        """如果 query 含中文，先翻译为英文再用英文知识库检索。"""
        if not re.search(r'[一-鿿]', query):
            return query

        t0 = time.perf_counter()
        try:
            translated = self._translate_via_llm(query)
            logger.bind(stage="translate").debug(
                f"zh={query[:60]} → en={translated[:80]}  "
                f"t={time.perf_counter() - t0:.3f}s"
            )
            return translated
        except Exception as e:
            logger.warning(f"Query translation failed, using original: {e}")
            return query

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """Execute the full retrieval pipeline: hybrid → rerank → parent-expand.

        Routes transactional questions to MySQL.

        Returns a list of dicts with keys: text, relevance_score, metadata.
        """
        if self.sql_retriever and self.query_analyzer.is_transactional_query(query):
            result = self.sql_retriever.retrieve(query)
            if not result.get("error"):
                return [{
                    "text": result["answer"],
                    "relevance_score": 1.0,
                    "metadata": {"source": "mysql", "sql": result["sql"]},
                }]

        reranked = self._retrieve_and_rerank(query)
        return self._expand_to_parents_structured(reranked)

    def retrieve_context(self, query: str) -> str:
        """Return concatenated context string for prompt injection.

        Routes transactional questions to MySQL, FAQ to Chroma.
        Context is capped at config.max_context_chars to keep prompt
        manageable and prevent retrieval noise from drowning conversation history.
        """
        t0 = time.perf_counter()

        # Route to MySQL if it's a transactional query
        if self.sql_retriever and self.query_analyzer.is_transactional_query(query):
            result = self.sql_retriever.retrieve(query)
            if not result.get("error"):
                context = (
                    f"[来自 OLIST 电商数据库的查询结果]\n"
                    f"SQL: {result['sql']}\n"
                    f"查询结果: {result['answer']}\n"
                )
                logger.bind(stage="retrieval").debug(
                    f"query={query[:60]}  route=mysql  "
                    f"rows={len(result.get('data', []))}  "
                    f"t={time.perf_counter() - t0:.3f}s"
                )
                return context
            # Fall through to Chroma on error

        reranked = self._retrieve_and_rerank(query)
        context = self._expand_to_parents(reranked)

        if len(context) > config.max_context_chars:
            context = context[:config.max_context_chars]

        logger.bind(stage="retrieval").debug(
            f"query={query[:60]}  route=chroma  reranked={len(reranked)}  "
            f"context_chars={len(context)}  t={time.perf_counter() - t0:.3f}s"
        )
        return context

    # ── retrieval stages ──

    def _retrieve_and_rerank(self, query: str) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()

        # B 方案: 中文提问 → 翻译为英文 → 检索英文知识库
        search_query = self._translate_to_english(query)

        if config.dynamic_weight_enabled:
            hybrid_retriever = self.vector_service.get_dynamic_hybrid_retriever()
        else:
            hybrid_retriever = self.vector_service.get_hybrid_retriever()

        docs = hybrid_retriever.invoke(search_query)
        logger.bind(stage="hybrid_retrieval").debug(
            f"query={query[:60]}  search_en={search_query[:60]}  "
            f"docs_retrieved={len(docs)}  "
            f"t={time.perf_counter() - t0:.3f}s"
        )

        if not docs:
            return []

        t1 = time.perf_counter()
        doc_texts = [d.page_content for d in docs]
        reranked = self.rerank_service.rerank(search_query, doc_texts, top_n=config.rerank_top_k)

        # Fallback: if rerank returns empty, use original top-k docs
        if not reranked:
            logger.bind(stage="rerank").warning(
                f"query={query[:60]}  rerank returned 0, falling back to top raw docs"
            )
            enriched = []
            for d in docs[:config.rerank_top_k]:
                enriched.append({
                    "text": d.page_content,
                    "relevance_score": 0.5,
                    "metadata": d.metadata,
                })
            return enriched

        logger.bind(stage="rerank").debug(
            f"query={query[:60]}  search_en={search_query[:60]}  "
            f"candidates={len(docs)}  kept={len(reranked)}  "
            f"t={time.perf_counter() - t1:.3f}s"
        )

        enriched = []
        for item in reranked:
            orig_doc = docs[item["index"]] if item["index"] < len(docs) else None
            enriched.append({
                "text": item["text"],
                "relevance_score": item["relevance_score"],
                "metadata": orig_doc.metadata if orig_doc else {},
            })
        return enriched

    def _expand_to_parents(self, reranked_results: List[Dict[str, Any]]) -> str:
        """Expand child chunks to parent contexts, return concatenated string."""
        if not reranked_results:
            return "无相关参考资料"

        seen_parent_ids = set()
        parent_texts = []

        for item in reranked_results:
            parent_id = item["metadata"].get("parent_id")
            if parent_id and parent_id not in seen_parent_ids:
                seen_parent_ids.add(parent_id)
                results = self.parent_chroma.get(where={"parent_id": parent_id})
                docs = results.get("documents", []) if results else []
                for doc_text in docs:
                    parent_texts.append(doc_text)

        if not parent_texts:
            return "\n\n".join(item["text"] for item in reranked_results)

        return "\n\n".join(parent_texts)

    def _expand_to_parents_structured(
        self, reranked_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Expand child chunks to parent contexts, return structured list.

        Each dict has: text, relevance_score, parent_id.
        """
        if not reranked_results:
            return []

        seen_parent_ids = set()
        results = []

        for item in reranked_results:
            parent_id = item["metadata"].get("parent_id")
            if parent_id and parent_id not in seen_parent_ids:
                seen_parent_ids.add(parent_id)
                chroma_results = self.parent_chroma.get(where={"parent_id": parent_id})
                docs = chroma_results.get("documents", []) if chroma_results else []
                for doc_text in docs:
                    results.append({
                        "text": doc_text,
                        "relevance_score": item["relevance_score"],
                        "parent_id": parent_id,
                    })

        if not results:
            for item in reranked_results:
                results.append({
                    "text": item["text"],
                    "relevance_score": item["relevance_score"],
                })

        return results

    # ── context helpers ──

    def sources_to_context(self, sources: List[Dict[str, Any]]) -> str:
        """Convert structured retrieve() results to context string.

        Used by api.py to build context once, then inject into the chain
        to avoid double retrieval (retrieve() + chain.invoke).
        """
        if not sources:
            return "无相关参考资料"
        context = "\n\n".join(s["text"] for s in sources)
        if len(context) > config.max_context_chars:
            context = context[:config.max_context_chars]
        return context

    # ── chain assembly ──

    def _get_chain(self):
        def format_for_prompt_template(value):
            return {
                "input": value["input"]["input"],
                "context": value["context"],
                "history": value["input"]["history"],
            }

        chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(
                    lambda x: x.get("context") or self.retrieve_context(x["input"])
                )
            }
            | RunnableLambda(format_for_prompt_template)
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain


if __name__ == '__main__':
    session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }
    res = RagService().chain.invoke({"input": "我之前问了什么"}, session_config)
    print(res)
