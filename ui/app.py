"""Unified Streamlit app — chat + upload with sidebar navigation.

Usage:
  streamlit run ui/app.py --server.port=8501
"""

from __future__ import annotations

import sys
import os
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from loguru import logger

from src import config
config.setup()

from src.knowledge_base import KnowledgeBaseService
from src.rag import RagService


# ═══════════════════════════════════════════════════════════════
# Cached services — initialized once per process, shared across
# all browser tabs and page switches.
# ═══════════════════════════════════════════════════════════════

@st.cache_resource
def get_kb_service() -> KnowledgeBaseService:
    return KnowledgeBaseService()


@st.cache_resource
def get_rag_service() -> RagService:
    return RagService()


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def get_chunk_count() -> int:
    """Return total chunks in the Chroma collection, or -1 on error."""
    try:
        kb = get_kb_service()
        return kb.vector_service.get_chunk_count()
    except Exception as e:
        logger.warning(f"获取知识库文档块数量失败：{e}")
        return -1


# ═══════════════════════════════════════════════════════════════
# Chat page
# ═══════════════════════════════════════════════════════════════

def chat_page() -> None:
    st.title("智能客服")
    st.divider()

    # --- session init ---
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())[:8]

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": "你好，有什么可以帮助你？"}
        ]

    # --- service init with error handling ---
    try:
        rag = get_rag_service()
    except Exception as e:
        logger.error(f"chat_page 服务初始化失败：{e}")
        st.error(f"服务初始化失败，请检查 API Key 配置：{e}")
        return

    # --- empty KB warning ---
    chunk_count = get_chunk_count()
    if chunk_count == 0:
        st.info("知识库暂无文档，请先在「知识库管理」页面上传文件。")
    elif chunk_count < 0:
        st.warning("无法获取知识库状态，向量数据库可能未就绪。")

    # --- chat history ---
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    # --- chat input ---
    prompt = st.chat_input()
    if not prompt:
        return

    # Show user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    # Generate response
    with st.chat_message("assistant"):
        try:
            # Stream answer
            session_cfg = {"configurable": {"session_id": st.session_state["session_id"]}}
            ai_chunks = []
            stream = rag.chain.stream({"input": prompt}, session_cfg)

            def capture(generator, cache_list):
                for chunk in generator:
                    cache_list.append(chunk)
                    yield chunk

            st.write_stream(capture(stream, ai_chunks))

            st.session_state["messages"].append({
                "role": "assistant",
                "content": "".join(ai_chunks),
            })

        except Exception as e:
            logger.error(f"生成回答失败：{e}")
            st.error(f"生成回答失败：{e}")


# ═══════════════════════════════════════════════════════════════
# Upload page
# ═══════════════════════════════════════════════════════════════

def upload_page() -> None:
    st.title("知识库管理")
    st.divider()

    # --- service init with error handling ---
    try:
        kb = get_kb_service()
    except Exception as e:
        logger.error(f"upload_page 服务初始化失败：{e}")
        st.error(f"服务初始化失败，请检查配置：{e}")
        return

    # --- current KB status ---
    chunk_count = get_chunk_count()
    if chunk_count >= 0:
        st.metric("当前知识库文档块", chunk_count)
    else:
        st.warning("无法获取知识库状态")

    st.divider()

    # --- supported formats hint ---
    allowed = config.allowed_file_types
    st.caption(f"支持格式：{', '.join(allowed)}")

    uploaded_file = st.file_uploader(
        "选择文件上传至知识库",
        type=allowed,
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name
        file_size = uploaded_file.size / 1024

        st.subheader(f"文件名: {file_name}")
        st.write(f"大小: {file_size:.1f} KB")

        with st.spinner("解析并入库中..."):
            try:
                file_bytes = uploaded_file.getvalue()
                result = kb.upload_by_file(file_bytes, file_name)

                if result.startswith("[Success]"):
                    new_count = get_chunk_count()
                    st.success(result)
                    if new_count >= 0:
                        st.metric("更新后文档块总数", new_count)
                elif result.startswith("[Repeat]"):
                    st.info(result)
                elif result.startswith("[Error]"):
                    st.error(result)
                else:
                    st.warning(result)

            except Exception as e:
                logger.error(f"上传失败：{e}")
                st.error(f"上传失败：{e}")

    else:
        # Empty state guidance
        st.info("请选择一个文件上传，系统将自动解析文本并建立索引。")


# ═══════════════════════════════════════════════════════════════
# Main — sidebar navigation
# ═══════════════════════════════════════════════════════════════

st.set_page_config(page_title="智服猫", page_icon="🐱", layout="wide")

with st.sidebar:
    st.title("📋 导航")
    page = st.radio(
        "选择页面",
        ["💬 智能客服", "📁 知识库管理"],
        label_visibility="collapsed",
    )

if page == "💬 智能客服":
    chat_page()
else:
    upload_page()
