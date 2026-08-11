# RAG API TZ 镜像打包说明

这个目录负责把 `rag_api_tz` 打包成独立 Docker 镜像。它不会把当前 conda 环境 `flash_attn_env` 原样复制进去，也不会默认把 PDF、FAISS 向量库、embedding/reranker 模型打进镜像。

## 为什么不复制 conda 环境

`flash_attn_env` 里通常包含 notebook、调试工具、缓存、GUI 包、重复 CUDA wheel 等运行服务不需要的内容。当前服务实际入口是 FastAPI + LangChain 检索，核心依赖是 torch、FAISS、sentence-transformers、transformers、pdf2image/poppler。镜像只安装 `requirements-runtime.txt` 中的运行依赖。

## 文件说明

- `Dockerfile`：基于 PyTorch CUDA runtime 镜像，安装服务运行依赖和系统 PDF 工具。
- `requirements-runtime.txt`：从当前项目依赖中收敛出来的运行依赖，避免使用本机绝对路径 wheel。
- `build_image.sh`：构建、导出、推送和 smoke test 脚本。
- `../.dockerignore`：忽略 `.env`、日志、PDF、向量库和图片缓存，避免敏感信息和大数据进入镜像。

## 日志

镜像内默认配置：

```dotenv
LOG_TO_STDOUT=1
LOG_TO_FILE=0
LOG_DIR=/app/log
```

业务日志会输出到容器 stdout，可直接通过 `docker logs material-rag-service` 查看，也方便被 Kubernetes / Docker 日志驱动采集。

如果需要同时保留文件日志，运行时打开 `LOG_TO_FILE` 并挂载日志目录：

```bash
docker run -d \
  --name material-rag-service \
  -e LOG_TO_FILE=1 \
  -v "$PWD/log:/app/log" \
  material-rag-service:1.0.3
```

## 常用构建

```bash
docker-package/build_image.sh
```

默认生成：

```text
material-rag-service:1.0.3
```

指定 tag：

```bash
docker-package/build_image.sh --tag material-rag-service:1.0.3
```

导出离线包：

```bash
docker-package/build_image.sh \
  --tag material-rag-service:1.0.3 \
  --save material-rag-service-1.0.3.tar
```

## flash-attn

当前代码没有直接 import `flash_attn`，默认不安装。这样镜像更小，也避免 wheel 与容器 Python/CUDA/Torch ABI 不匹配。

如果后续确认必须安装，把与容器环境匹配的 wheel 放到：

```text
wheels/flash_attn*.whl
```

然后构建：

```bash
docker-package/build_image.sh --install-flash-attn
```

注意：当前 Dockerfile 默认基础镜像是：

```text
pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime
```

flash-attn wheel 必须匹配这个镜像里的 Python、PyTorch、CUDA 和 CXX11 ABI。

## 运行容器

模型、向量库、PDF 和图片缓存建议挂载：

```bash
docker run -d \
  --name material-rag-service \
  --gpus all \
  -p 8080:8080 \
  --env-file .env \
  -e DB_FAISS_PATH=/app/vectorstore/all_complete \
  -e PDF_PATH=/app/static/pdf \
  -e EMBEDDING_MODEL_NAME=/models/bge-m3 \
  -e RERANKER_MODEL_NAME=/models/bge-reranker-base \
  -v /home/zhd/Models:/models:ro \
  -v "$PWD/vectorstore/all_complete:/app/vectorstore/all_complete:ro" \
  -v "$PWD/static/pdf:/app/static/pdf:ro" \
  -v "$PWD/static/images:/app/static/images" \
  material-rag-service:1.0.3
```

指定使用两张卡：

```bash
docker run -d \
  --name material-rag-service \
  --gpus '"device=0,1"' \
  --shm-size=8g \
  -p 8080:8080 \
  --env-file .env \
  -e RETRIEVAL_GPU_IDS=0,1 \
  -e EMBEDDING_DEVICE=auto \
  -e RERANKER_DEVICE=auto \
  -e EMBEDDING_MULTI_PROCESS=1 \
  -v /home/zhd/Models:/models:ro \
  -v "$PWD/vectorstore/all_complete:/app/vectorstore/all_complete:ro" \
  -v "$PWD/static/pdf:/app/static/pdf:ro" \
  -v "$PWD/static/images:/app/static/images" \
  material-rag-service:1.0.3
```

注意：当前 `HuggingFaceCrossEncoder` reranker 是单设备模型；多卡主要用于 embedding 的多进程能力。`EMBEDDING_MULTI_PROCESS=1` 在 Docker 中需要较大的 `/dev/shm`，建议加 `--shm-size=8g`，否则首次检索时可能因 `SIGBUS` 退出。变更卡数后需要重启容器。

健康检查：

```bash
curl http://127.0.0.1:8080/health
```

工具清单：

```bash
curl -H 'X-API-Key: my-secret-key-123' http://127.0.0.1:8080/api/v1/tools
```

## Smoke Test

因为服务在启动时会加载 FAISS、embedding 模型和 reranker，smoke test 需要挂载真实模型和向量库：

```bash
docker-package/build_image.sh \
  --smoke-test \
  --models-dir /home/zhd/Models \
  --vectorstore-dir ./vectorstore/all_complete \
  --pdf-dir ./static/pdf
```

如果你的路径不同，按实际路径传入即可。

## 与 Agent 配合

Agent 容器里推荐配置：

```dotenv
MATERIAL_TOOL_BACKEND=http
MATERIAL_API_BASE_URL=http://rag:8080
MATERIAL_API_KEY=<rag 的 API_KEYS 中某个值>
MATERIAL_API_MODE=retrieval
```

如果不使用 compose 网络，把 `rag` 换成 RAG 服务所在机器的 IP。

## 基于当前 conda 环境打包

如果 Docker Hub / PyTorch 基础镜像拉取困难，也可以把当前 `flash_attn_env` 环境作为快照打进镜像：

```bash
docker-package/build_from_conda_env.sh \
  --apt-mirror https://mirrors.tuna.tsinghua.edu.cn/ubuntu \
  --tag material-rag-service:1.0.3-conda \
  --save material-rag-service-1.0.3-conda.tar
```

该快照方式默认使用 `ubuntu:24.04` 作为轻量 Linux 基础镜像；也可以通过 `--base-image` 换成你本机已有的 Ubuntu 镜像。

这种方式会把 `/home/zhd/anaconda3/envs/flash_attn_env` 原路径打进容器，优点是最接近当前已跑通环境；缺点是镜像会很大，且包含 conda 环境里的冗余包。首次执行会生成：

```text
docker-package/flash_attn_env.tar.gz
```

后续如果环境变了，需要加 `--repack-env` 重新打包。
