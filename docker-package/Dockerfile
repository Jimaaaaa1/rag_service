ARG BASE_IMAGE=pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    LOG_TO_STDOUT=1 \
    LOG_TO_FILE=0 \
    LOG_DIR=/app/log \
    RETRIEVAL_GPU_IDS= \
    EMBEDDING_DEVICE=auto \
    RERANKER_DEVICE=auto \
    EMBEDDING_MULTI_PROCESS=0 \
    DB_FAISS_PATH=/app/vectorstore/all_complete \
    PDF_PATH=/app/static/pdf \
    EMBEDDING_MODEL_NAME=/models/bge-m3 \
    RERANKER_MODEL_NAME=/models/bge-reranker-base

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY docker-package/requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-runtime.txt

ARG INSTALL_FLASH_ATTN=0
COPY wheels ./wheels
RUN if [ "$INSTALL_FLASH_ATTN" = "1" ]; then \
        python -m pip install --no-cache-dir ./wheels/flash_attn*.whl; \
    else \
        echo "Skipping flash-attn install. Set --build-arg INSTALL_FLASH_ATTN=1 and provide wheels/flash_attn*.whl to enable it."; \
    fi

COPY app ./app
COPY rag ./rag
COPY logger ./logger
COPY main_stream.py ./

RUN useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/log /app/static/images /app/static/pdf /app/vectorstore/all_complete /app/.cache/huggingface \
    && chown -R app:app /app

USER app
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=2m --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

CMD ["uvicorn", "main_stream:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
