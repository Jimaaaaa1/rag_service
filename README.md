# rag_api_tz

`rag_api_tz` 是主 Agent 的外部资料检索服务。当前服务只负责接收问题、执行完整 `_retrieve_sources` 检索流程，并返回可供主 Agent 生成答案的参考证据。

## 定位

- 主 Agent 调用 `POST /api/v1/searchMaterialDocs` 获取资料证据。
- 本项目负责 FAISS 向量检索、BM25、结构化编码索引、rerank、证据合并和资料页图片生成。
- 编码解析、答案生成、多轮改写、BOM 审批等业务编排由主 Agent 负责。

## 目录

```text
.
├── app/
│   ├── api_template.py          # 检索接口请求模型
│   ├── auth.py                  # X-API-Key 鉴权
│   ├── config.py                # API_KEYS 配置
│   ├── rag_service.py           # 完整检索流程
│   └── utils.py                 # PDF 页面图片/PDF URL 生成
├── logger/
│   └── logger.py                # stdout/文件日志
├── rag/
│   ├── config.py                # 检索路径和模型配置
│   ├── score_Reranker.py        # reranker 适配
│   ├── structured_code_index.py # 结构化编码索引
│   └── vector_db.py             # FAISS 加载
├── scripts/
│   └── test_references.py       # 检索结果测试脚本
├── static/
│   └── pdf/                     # 资料 PDF
├── vectorstore/
│   └── all_complete/            # 默认 FAISS 向量库
└── main_stream.py               # 服务入口
```

运行时会自动创建：

```text
log/
static/images/
```

## 配置

主要配置来自 `.env`：

```dotenv
DB_FAISS_PATH=./vectorstore/all_complete
EMBEDDING_MODEL_NAME=/models/bge-m3
RERANKER_MODEL_NAME=/models/bge-reranker-base
PDF_PATH=./static/pdf
MATERIAL_SEARCH_MAX_TOP_K=3
PUBLIC_BASE_URL=

RETRIEVAL_GPU_IDS=
EMBEDDING_DEVICE=auto
RERANKER_DEVICE=auto
EMBEDDING_MULTI_PROCESS=false

LOG_TO_STDOUT=true
LOG_TO_FILE=false
LOG_DIR=log

API_KEYS=my-secret-key-123
```

`EMBEDDING_MODEL_NAME` 和 `RERANKER_MODEL_NAME` 需要填写服务进程可见的路径。Docker 部署时，宿主机 `/home/zhd/Models` 挂载到容器 `/models`，因此应使用 `/models/bge-m3`、`/models/bge-reranker-base`；本机直接运行 Python 时再改回宿主机实际路径。

`PUBLIC_BASE_URL` 用于生成 PDF 和图片 URL。经过主 Agent、Nginx 或内网地址转发时，建议配置为浏览器或调用方可访问的 RAG 服务地址，例如 `http://服务器IP:8080`。

GPU 配置需要在服务启动前设置。当前框架支持：

- embedding：`sentence-transformers` 支持 `multi_process`，可通过 `EMBEDDING_MULTI_PROCESS=true` 使用多张可见 CUDA 卡做批量 embedding。
- reranker：当前 `HuggingFaceCrossEncoder` wrapper 只支持单设备 `device`，不是模型并行。
- Docker 中开启 `EMBEDDING_MULTI_PROCESS=true` 时需要加 `--shm-size=8g`，否则默认 `/dev/shm` 太小，首次检索可能触发 `SIGBUS` 导致容器退出。
- 已加载模型不能通过接口热切换 GPU；需要按 `/api/v1/gpuConfig` 返回的配置重启服务。

## 启动

```bash
/home/zhd/anaconda3/envs/flash_attn_env/bin/python main_stream.py
```
```bash
docker run --rm \
  --name material-rag-service \
  --gpus all \
  --shm-size=8g \
  -p 8080:8080 \
  --env-file .env \
  -v /home/zhd/Models:/models:ro \
  -v "$PWD/vectorstore/all_complete:/app/vectorstore/all_complete:ro" \
  -v "$PWD/static/pdf:/app/static/pdf:ro" \
  -v "$PWD/static/images:/app/static/images" \
  material-rag-service:1.0.3
```
默认监听：

```text
http://0.0.0.0:8080
```

健康检查：

```bash
curl http://localhost:8080/health
```

## 接口

### 工具清单

```text
GET /api/v1/tools
X-API-Key: my-secret-key-123
```

### GPU 配置状态

```text
GET /api/v1/gpuConfig
X-API-Key: my-secret-key-123
```

生成 2 卡部署配置：

```bash
curl -X POST http://localhost:8080/api/v1/gpuConfig \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: my-secret-key-123' \
  -d '{"gpuCount": 2}'
```

该接口返回建议的环境变量和 Docker `--gpus` 参数；实际生效需要重启容器。

### 资料检索

```text
POST /api/v1/searchMaterialDocs
Content-Type: application/json
X-API-Key: my-secret-key-123
```

请求体支持 `query`，也兼容 `question`：

```json
{
  "query": "查询物料编码 ACQJ25X50-20S 的名称、规格型号、单位、状态和关键参数",
  "topK": 3
}
```

返回 `data.evidences[]`，每条证据包含：

```text
evidenceId, source, page, image, pdf, content, excerpt, relevance, documentType, matchMethod
```

## 检索流程

1. 加载 `vectorstore/all_complete` FAISS 向量库。
2. 从 docstore 构建 BM25 索引。
3. 构建结构化编码索引，提升型号类检索命中。
4. 调用 `_retrieve_sources` 合并结构化编码命中、向量检索、BM25 和 reranker 结果。
5. 按 `MATERIAL_SEARCH_MAX_TOP_K` 截断证据数量。
6. 从 `static/pdf` 渲染证据页图片到 `static/images`，并返回 URL。

## 测试

```bash
scripts/test_references.py \
  -u http://127.0.0.1:8080 \
  -k my-secret-key-123 \
  -q "查询物料编码 ACQJ25X50-20S 的名称、规格型号、单位、状态和关键参数" \
  -n 3 \
  --check-links
```
