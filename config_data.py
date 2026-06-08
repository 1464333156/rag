
import os
from dotenv import load_dotenv

load_dotenv()

# HuggingFace 镜像
if not os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 禁用 Chroma 遥测
os.environ["ANONYMIZED_TELEMETRY"] = "False"

md5_path = "./md5.text"

# Chroma
collection_name="rag"
persist_directory="./chroma_db"

# spliter
chunk_size= 1000
chunk_overlap= 100
separators =["\n\n","\n",".","!","?","。","！","？"," ",""]

max_spliter_char_number= 1000  # 文本分割阈值

# RAG检索优化配置
parent_chunk_size = 2000          # 父块最大字符数
parent_chunk_overlap = 200        # 父块重叠字符数
hybrid_retrieval_k = 20           # 混合检索召回数量
bm25_weight = 0.5                 # BM25在RRF融合中的权重
rerank_top_k = 5                  # Rerank后保留数量
rerank_model = "gte-rerank"       # DashScope Rerank模型名称

# 多格式文档处理配置
allowed_file_types = ["pdf", "docx", "pptx", "xlsx", "md", "txt", "png", "jpg", "jpeg", "bmp", "tiff"]
ocr_min_text_length = 50          # PDF提取文字少于此值时触发OCR回退
ocr_max_file_size_mb = 10         # OCR处理的单文件最大体积(MB)

# 相似度K值
similarity_threshold =1     # 检索返回匹配的文档数量

# DeepSeek API
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
deepseek_base_url = "https://api.deepseek.com"
chat_model_name = "deepseek-chat"

# DashScope Embedding API
dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", "")
embedding_model_name = "text-embedding-v4"

# 阿里云OCR配置
alibabacloud_access_key_id = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID", "")
alibabacloud_access_key_secret = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET", "")

#
session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}