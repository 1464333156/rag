
import os
from dotenv import load_dotenv# 加载环境变量

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# 禁用 Chroma 遥测（必须在 Chroma 导入前设置）
os.environ["ANONYMIZED_TELEMETRY"] = "False"


_setup_done = False


def setup():
    """应用全局环境配置（幂等，仅首次调用生效）。

    入口点（api, ui, eval, scripts）在启动时调用一次。
    src/ 下的库模块不调用此函数——它们只 import config 值。
    """
    global _setup_done
    if _setup_done:
        return
    _setup_done = True

    # 清除系统代理（Windows 注册表代理常导致 SSL 错误）
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        os.environ.pop(k, None)

    # 强制禁用 requests 库的代理（DashScope SDK 依赖 requests）
    import requests as _requests
    _original_session_request = _requests.Session.request

    def _patched_request(self, method, url, **kwargs):
        kwargs.setdefault("proxies", {"http": "", "https": ""})
        kwargs.setdefault("verify", True)
        return _original_session_request(self, method, url, **kwargs)

    _requests.Session.request = _patched_request

    # HuggingFace 镜像
    if not os.getenv("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

md5_path = os.path.join(_PROJECT_ROOT, "data", "md5.text")

# Chroma
collection_name="rag"
persist_directory = os.path.join(_PROJECT_ROOT, "data", "chroma_db")

# spliter
chunk_size= 1000
chunk_overlap= 100
separators =["\n\n","\n",".","!","?","。","！","？"," ",""]

max_spliter_char_number= 1000  # 文本分割阈值

# RAG检索优化配置
parent_chunk_size = 2000          # 父块最大字符数
parent_chunk_overlap = 200        # 父块重叠字符数
max_context_chars = 3000          # 注入LLM的检索上下文最大字符数（避免过长淹没对话历史）
hybrid_retrieval_k = 20           # 混合检索召回数量
bm25_weight = 0.5                 # BM25在RRF融合中的权重
rerank_top_k = 5                  # Rerank后保留数量
rerank_model = "gte-rerank"       # DashScope Rerank模型名称

# Dynamic Weight RRF 配置
dynamic_weight_enabled = True      # 启用动态权重（False 则回退到固定 bm25_weight）
bm25_weight_min = 0.2              # BM25 权重下限
bm25_weight_max = 0.8              # BM25 权重上限
rrf_k = 60                         # RRF 融合平滑常数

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

# FastAPI Server 配置
server_host = os.getenv("SERVER_HOST", "0.0.0.0")
server_port = int(os.getenv("SERVER_PORT", "8000"))
log_level = os.getenv("LOG_LEVEL", "INFO")
log_dir = os.getenv("LOG_DIR", os.path.join(_PROJECT_ROOT, "logs"))

# MySQL OLIST 配置
mysql_host = os.getenv("MYSQL_HOST", "localhost")
mysql_port = int(os.getenv("MYSQL_PORT", "3306"))
mysql_user = os.getenv("MYSQL_USER", "root")
mysql_password = os.getenv("MYSQL_PASSWORD", "")
mysql_db = os.getenv("MYSQL_DB", "olist")


class Settings:
    """Validated settings facade — validates required API keys on access."""

    @staticmethod
    def validate():
        missing = []
        if not dashscope_api_key:
            missing.append("DASHSCOPE_API_KEY")
        if not deepseek_api_key:
            missing.append("DEEPSEEK_API_KEY")
        if missing:
            keys = ", ".join(missing)
            raise RuntimeError(
                f"Missing required API keys: {keys}. "
                f"Set them in .env or environment variables."
            )

    @staticmethod
    def summary():
        return {
            "embedding_model": embedding_model_name,
            "chat_model": chat_model_name,
            "rerank_model": rerank_model,
            "hybrid_retrieval_k": hybrid_retrieval_k,
            "rerank_top_k": rerank_top_k,
            "dynamic_weight_enabled": dynamic_weight_enabled,
            "collection": collection_name,
            "persist_dir": persist_directory,
        }