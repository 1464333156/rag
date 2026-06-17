"""
基于Streamlit完成WEB网页上传服务
支持多格式文件：PDF、DOCX、PPTX、XLSX、MD、TXT、图片
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import time

from src import config
config.setup()

from src.knowledge_base import KnowledgeBaseService


st.title("知识库更新服务")

uploader_file = st.file_uploader(
    "请上传文件 (支持 PDF/DOCX/PPTX/XLSX/MD/TXT/图片)",
    type=config.allowed_file_types,
    accept_multiple_files=False,
)

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if uploader_file is not None:
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size / 1024
    st.subheader(f"文件名: {file_name}")
    st.write(f"格式: {file_type}  |  大小: {file_size:.2f} KB")

    with st.spinner("载入知识库中..."):
        time.sleep(1)
        file_bytes = uploader_file.getvalue()
        result = st.session_state["service"].upload_by_file(file_bytes, file_name)
        st.write(result)
