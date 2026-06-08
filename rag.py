from __future__ import annotations
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from file_history_store import get_history
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from rerank_service import RerankService


class RagService(object):
    def __init__(self):

        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(
                model=config.embedding_model_name,
                dashscope_api_key=config.dashscope_api_key,
            )
        )

        self.rerank_service = RerankService()

        self.parent_chroma = Chroma(
            collection_name=config.collection_name + "_parent",
            embedding_function=self.vector_service.embedding,
            persist_directory=config.persist_directory,
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的已知参考资料为主，"
                 "简洁和专业的回答用户问题。参考资料:{context}。"),
                ("system", "并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("user", "请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatOpenAI(
            model=config.chat_model_name,
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            streaming=True,
        )

        self.chain = self.__get_chain()

    def __get_chain(self):
        hybrid_retriever = self.vector_service.get_hybrid_retriever()

        def retrieve_and_rerank(query: str):
            docs = hybrid_retriever.invoke(query)
            if not docs:
                return []
            doc_texts = [d.page_content for d in docs]
            reranked = self.rerank_service.rerank(query, doc_texts, top_n=config.rerank_top_k)
            enriched = []
            for item in reranked:
                orig_doc = docs[item["index"]] if item["index"] < len(docs) else None
                enriched.append({
                    "text": item["text"],
                    "relevance_score": item["relevance_score"],
                    "metadata": orig_doc.metadata if orig_doc else {},
                })
            return enriched

        def expand_to_parents(reranked_results):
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

        def retrieve_context(query: str):
            reranked = retrieve_and_rerank(query)
            return expand_to_parents(reranked)

        def format_for_prompt_template(value):
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(lambda x: retrieve_context(x["input"]))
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
