# 智服猫 — 电商智能客服 RAG 系统

基于 RAG（检索增强生成）的电商智能客服问答系统。支持 FAQ 文档检索与 OLIST 电商数据库实时 Text-to-SQL 查询，通过混合检索（向量语义 + BM25 关键词 + 动态权重 RRF 融合）+ Cross-Encoder 精排，结合 DeepSeek 大模型流式生成中文客服回答。提供 FastAPI REST API、Docker Compose 部署与 Streamlit 交互界面。

## 核心架构

用户提问后系统自动分流：

| 问题类型 | 路由目标 | 处理方式 |
|----------|----------|----------|
| FAQ / 政策咨询（"如何退货"） | Chroma 知识库 | 混合检索 → Rerank 精排 → Parent 上下文扩展 |
| 数据统计查询（"总共有多少订单"） | MySQL OLIST 数据库 | LLM 生成 SQL → 执行 → 格式化为客服口语 |

路由由 `QueryAnalyzer` 规则引擎完成（零 API 调用，毫秒级延迟）。查询自适应的动态权重 RRF 融合根据问句特征自动调整 BM25/向量权重（0.2~0.8）。文档采用 Parent-Child 双层分块：小块精确匹配，大块提供完整上下文。中文提问自动翻译后检索英文知识库。

```
用户提问
    │
    ▼
┌─────────────────────────────────────────────┐
│  FastAPI (api/app.py)                       │
│  Request ID 注入 → CORS → 路由               │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  RagService — 核心编排                       │
│                                             │
│  QueryAnalyzer 分类                          │
│  ├── 数据查询 → SqlRetriever (Text-to-SQL)   │
│  └── FAQ 查询 → DynamicHybridRetriever       │
│       ├── Chroma 向量检索                     │
│       ├── BM25 关键词检索                     │
│       ├── 动态权重 RRF 融合                   │
│       ├── Cross-Encoder 精排 (Top 5)          │
│       └── Parent 上下文扩展                   │
│                                             │
│  Prompt 组装 → DeepSeek LLM 流式生成          │
└─────────────────────────────────────────────┘
```

## 项目结构

```
KnowledgeBase-RAG-LLM-System/
├── api/
│   └── app.py                       # FastAPI 入口（/health /upload /chat）
├── src/
│   ├── rag.py                       # RAG 核心服务：检索管线 + LLM 链组装
│   ├── knowledge_base.py            # 文档解析、Parent-Child 分块、向量库写入
│   ├── vector_stores.py             # Chroma 向量库 + BM25 混合检索 + 连接池
│   ├── dynamic_weight_retriever.py  # 查询自适应动态权重 RRF 检索器
│   ├── query_analyzer.py            # 查询分类 + 动态权重计算（规则引擎）
│   ├── sql_retriever.py             # Text-to-SQL OLIST 数据库查询（连接池化）
│   ├── rerank_service.py            # DashScope gte-rerank Cross-Encoder 精排
│   ├── ocr_service.py               # 阿里云 OCR 扫描件识别
│   ├── history.py                   # 会话历史（JSON 文件持久化）
│   ├── config.py                    # 全局配置 + setup() 环境初始化
│   ├── models.py                    # Pydantic 请求/响应模型
│   ├── middleware.py                # 请求 ID 中间件（全链路追踪）
│   └── logging_config.py            # Loguru 日志配置
├── ui/
│   ├── app.py                       # Streamlit 统一界面（聊天 + 上传，侧边栏导航）
│   ├── chat.py                      # 独立聊天界面
│   └── upload.py                    # 独立上传界面
├── eval/
│   └── retrieval.py                 # 检索评估框架（5 方案对比）
├── scripts/
│   ├── setup_bitext.py              # Bitext 客服数据集导入
│   └── setup_olist.py               # OLIST 数据库初始化
├── tests/
│   ├── test_knowledge_base.py
│   ├── test_vector_stores.py
│   ├── test_dynamic_weight_retriever.py
│   ├── test_query_analyzer.py
│   ├── test_rerank_service.py
│   └── test_ocr_service.py
├── docker/
│   ├── Dockerfile                   # 多阶段构建
│   └── docker-compose.yml           # 双服务编排
├── data/
│   ├── chroma_db/                   # Chroma 向量库持久化
│   └── md5.text                     # 已入库文件 MD5 去重记录
├── .dockerignore
├── .env.example                     # 环境变量模板
└── requirements.txt
```

## 快速开始

### 前置条件

- Python 3.8+
- （可选）Docker
- （可选）MySQL 8.0（如需 OLIST 数据查询功能）

### 本地运行

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，至少填入：
#   DEEPSEEK_API_KEY=sk-xxx        # DeepSeek 大模型（必填）
#   DASHSCOPE_API_KEY=sk-xxx       # DashScope 嵌入 + Rerank（必填）

# 3. 启动 API
uvicorn api.app:app --host 0.0.0.0 --port 8000

# 4. 启动 Streamlit（另开终端）
streamlit run ui/app.py --server.port=8501
```

服务地址：

| 界面 | 地址 |
|------|------|
| 统一界面（聊天 + 上传） | http://localhost:8501 |
| API 文档 (Swagger) | http://localhost:8000/docs |
| 健康检查 | http://localhost:8000/health |

### Docker 部署

```bash
cp .env.example .env
# 编辑 .env 填入 API Key

docker compose -f docker/docker-compose.yml up -d --build
```

两个容器启动后：

| 服务 | 端口 |
|------|------|
| FastAPI 后端 | 8000 |
| Streamlit 界面 | 8501 |

## API 接口

### `GET /health`

```json
{"status": "ok", "version": "1.0.0", "store_status": "ready (13344 chunks)"}
```

### `POST /upload`

上传文档文件（`multipart/form-data`），支持格式：`pdf` `docx` `pptx` `xlsx` `md` `txt` `png` `jpg` `jpeg` `bmp` `tiff`。

```json
{"status": "success", "message": "[Success] 文件已入库: 手册.pdf", "filename": "手册.pdf", "chunk_count": 150}
```

### `POST /chat`

```json
// 请求
{"question": "总共有多少订单？", "session_id": "user-001"}

// 响应
{
  "answer": "您好！目前平台订单总数是 99,441 笔。请问还有什么可以帮助您的？",
  "sources": [{"text": "...", "relevance_score": 1.0, "chunk_id": null}],
  "latency_ms": 3410.0
}
```

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `DEEPSEEK_API_KEY` | 是 | — | DeepSeek API Key |
| `DASHSCOPE_API_KEY` | 是 | — | DashScope 向量化 + Rerank |
| `MYSQL_PASSWORD` | 否 | — | 不配则禁用 SQL 检索，退化为纯向量 RAG |
| `MYSQL_HOST` | 否 | `localhost` | MySQL 地址 |
| `MYSQL_PORT` | 否 | `3306` | MySQL 端口 |
| `MYSQL_USER` | 否 | `root` | MySQL 用户 |
| `MYSQL_DB` | 否 | `olist` | MySQL 数据库 |
| `ALIBABA_CLOUD_ACCESS_KEY_ID` | 否 | — | OCR AccessKey（处理扫描件） |
| `ALIBABA_CLOUD_ACCESS_KEY_SECRET` | 否 | — | OCR Secret |
| `SERVER_HOST` | 否 | `0.0.0.0` | API 监听地址 |
| `SERVER_PORT` | 否 | `8000` | API 端口 |
| `LOG_LEVEL` | 否 | `INFO` | 日志级别 |

## 检索参数（`src/config.py` 可调）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `chunk_size` | 1000 | 子块字符数 |
| `parent_chunk_size` | 2000 | 父块字符数 |
| `hybrid_retrieval_k` | 20 | 混合检索各检索器召回数 |
| `rerank_top_k` | 5 | Rerank 精排保留数 |
| `dynamic_weight_enabled` | `True` | 启用查询自适应动态权重 |
| `bm25_weight_min` / `bm25_weight_max` | 0.2 / 0.8 | 动态权重范围 |
| `rrf_k` | 60 | RRF 融合平滑常数 |
| `max_context_chars` | 3000 | 注入 LLM 的上下文上限 |

## 检索评估

```bash
python eval/retrieval.py          # 控制台对比表
python eval/retrieval.py --json   # JSON 输出
```

对比 5 种方案：Vector / BM25 / Hybrid / Hybrid+Rerank / Hybrid+Rerank+Dynamic（动态权重）。

## 常见问题

**不配 MySQL 能运行吗？** 可以，系统自动退化为纯向量 RAG，FAQ 问答和文档上传完全正常。

**为什么中文提问能检索英文知识库？** 自动检测中文并通过 DeepSeek 翻译为英文后检索，最终回答强制中文输出。

**Docker 中如何连接宿主机 MySQL？** compose 已配置 `MYSQL_HOST=host.docker.internal`，Docker Desktop 适用。

**如何接入自己的数据库？** 修改 `src/sql_retriever.py` 中的 `OLIST_SCHEMA` 和 `SQL_FEW_SHOT`，调整 `src/query_analyzer.py` 的路由规则。

## 技术栈

| 层级 | 技术 |
|------|------|
| LLM | DeepSeek (deepseek-chat) |
| 嵌入 | DashScope text-embedding-v4 |
| Rerank | DashScope gte-rerank |
| 向量库 | ChromaDB |
| 关键词检索 | rank_bm25 (BM25Okapi) |
| RAG 框架 | LangChain |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| 文档解析 | Unstructured + python-docx + openpyxl + python-pptx + pdf2image |
| OCR | 阿里云 OCR |
| 数据库 | PyMySQL + DBUtils 连接池 |
| 日志 | Loguru |
| 容器化 | Docker + Docker Compose |
