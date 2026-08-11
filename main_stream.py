import asyncio
import os
import re
import uuid
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app.api_template import GpuConfigRequest, SearchMaterialDocsRequest
from app.auth import verify_api_key
from app.rag_service import rag_service
from app.utils import get_image_url_from_pdf_page, get_pdf_url_from_source
from logger.logger import main_logger
from rag.config import EMBEDDING_MULTI_PROCESS, MATERIAL_SEARCH_MAX_TOP_K, PROJECT_ROOT


app = FastAPI(
    title="RAG API TZ",
    version="1.0.3",
    description="Agent-facing material document retrieval API",
)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")


def _relevance_as_int(value: Any) -> int:
    try:
        if isinstance(value, str):
            return max(0, min(100, int(float(value.rstrip("%") or 0))))
        number = float(value)
        return max(0, min(100, int(number * 100 if number <= 1 else number)))
    except (TypeError, ValueError):
        return 0


def _page_from_source(source: str) -> int | None:
    match = re.search(r"output_(\d+)\.txt$", str(source))
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _limited_top_k(value: Any = None) -> int:
    try:
        requested = int(value) if value is not None else MATERIAL_SEARCH_MAX_TOP_K
    except (TypeError, ValueError):
        requested = MATERIAL_SEARCH_MAX_TOP_K
    return max(1, min(requested, max(1, int(MATERIAL_SEARCH_MAX_TOP_K))))


def _request_base_url(request: Request) -> str:
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    forwarded_host = (
        request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        or request.headers.get("host", "").split(",")[0].strip()
    )
    forwarded_prefix = request.headers.get("x-forwarded-prefix", "").strip().rstrip("/")
    if forwarded_proto and forwarded_host:
        return f"{forwarded_proto}://{forwarded_host}{forwarded_prefix}".rstrip("/")
    return str(request.base_url).rstrip("/")


def _tool_manifest() -> dict[str, Any]:
    max_top_k = _limited_top_k(None)
    return {
        "service": "rag_api_tz",
        "role": "external_tools",
        "version": app.version,
        "tools": [
            {
                "name": "search_material_docs",
                "title": "物料资料检索",
                "type": "retrieval",
                "recommendedForAgent": True,
                "method": "POST",
                "endpoint": "/api/v1/searchMaterialDocs",
                "description": "接收问题并返回完整检索流程得到的参考证据；答案生成由主 Agent 负责。",
                "request": {
                    "query": "string",
                    "question": "optional string alias",
                    "topK": f"1-{max_top_k}",
                },
                "responseData": {
                    "evidences": [
                        "evidenceId",
                        "source",
                        "page",
                        "image",
                        "pdf",
                        "content",
                        "excerpt",
                        "relevance",
                        "documentType",
                        "matchMethod",
                    ],
                    "sufficient": "boolean",
                    "warnings": "string[]",
                },
            },
            {
                "name": "gpu_config",
                "title": "GPU 部署配置状态",
                "type": "runtime_management",
                "recommendedForAgent": False,
                "method": "GET/POST",
                "endpoint": "/api/v1/gpuConfig",
                "description": "查看当前 CUDA/模型加载状态，或生成多卡部署环境变量；变更需要重启服务。",
            },
        ],
    }


def _torch_gpu_status() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {
            "torchAvailable": False,
            "error": str(exc),
            "cudaAvailable": False,
            "cudaDeviceCount": 0,
            "devices": [],
        }

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    devices = []
    for index in range(device_count):
        try:
            name = torch.cuda.get_device_name(index)
        except Exception:
            name = "unknown"
        devices.append({"index": index, "name": name})
    return {
        "torchAvailable": True,
        "torchVersion": getattr(torch, "__version__", ""),
        "cudaAvailable": cuda_available,
        "cudaDeviceCount": device_count,
        "devices": devices,
    }


def _current_gpu_config() -> dict[str, Any]:
    return {
        "cudaVisibleDevices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "retrievalGpuIds": os.getenv("RETRIEVAL_GPU_IDS", ""),
        "embeddingDevice": os.getenv("EMBEDDING_DEVICE", "auto"),
        "rerankerDevice": os.getenv("RERANKER_DEVICE", "auto"),
        "embeddingMultiProcess": EMBEDDING_MULTI_PROCESS,
    }


def _normalize_gpu_ids(request: GpuConfigRequest) -> list[str]:
    if request.gpuIds is not None:
        return [str(item).strip() for item in request.gpuIds if str(item).strip()]
    if request.gpuCount is None:
        return []
    return [str(index) for index in range(max(0, request.gpuCount))]


def _gpu_config_plan(request: GpuConfigRequest) -> dict[str, Any]:
    gpu_ids = _normalize_gpu_ids(request)
    use_gpu = bool(gpu_ids)
    embedding_multi_process = (
        bool(request.embeddingMultiProcess)
        if request.embeddingMultiProcess is not None
        else len(gpu_ids) > 1
    )
    env = {
        "RETRIEVAL_GPU_IDS": ",".join(gpu_ids),
        "CUDA_VISIBLE_DEVICES": ",".join(gpu_ids),
        "EMBEDDING_DEVICE": "auto",
        "RERANKER_DEVICE": "auto" if use_gpu else "cpu",
        "EMBEDDING_MULTI_PROCESS": "1" if embedding_multi_process else "0",
    }
    docker_run_args = []
    if gpu_ids:
        docker_run_args.extend(["--gpus", f"\"device={','.join(gpu_ids)}\""])
    if embedding_multi_process:
        docker_run_args.extend(["--shm-size", "8g"])
    return {
        "requestedGpuIds": gpu_ids,
        "restartRequired": True,
        "hotUpdateSupported": False,
        "reason": "CUDA device visibility and model placement are fixed when PyTorch and models are loaded.",
        "env": env,
        "dockerRunArgs": docker_run_args,
        "notes": [
            "Embedding uses sentence-transformers; EMBEDDING_MULTI_PROCESS=1 can use multiple visible CUDA devices for batched embedding.",
            "Docker's default /dev/shm is too small for embedding multi-process on large models; use --shm-size 8g or disable EMBEDDING_MULTI_PROCESS.",
            "The current HuggingFaceCrossEncoder reranker wrapper is single-device; RERANKER_DEVICE selects one GPU, it is not model-parallel.",
            "For high QPS, prefer multiple service replicas or workers pinned to different GPUs instead of one process trying to use all cards.",
        ],
    }


@app.post("/api/v1/searchMaterialDocs", summary="物料资料检索接口")
async def search_material_docs(
    request: SearchMaterialDocsRequest,
    http_request: Request,
    _=Depends(verify_api_key),
):
    task_id = str(uuid.uuid4())
    start_dt = datetime.now()
    top_k = _limited_top_k(request.topK)
    question = request.retrieval_question

    main_logger.info(
        f"[{task_id}] Start SearchMaterialDocs. TopK: {top_k}, Query: {question}"
    )

    try:
        docs = await rag_service.get_sources(question, top_k=top_k)
        evidences = []
        base_url = _request_base_url(http_request)
        image_tasks = [
            asyncio.to_thread(
                get_image_url_from_pdf_page,
                str((getattr(doc, "metadata", {}) or {}).get("source", "unknown")),
                base_url=base_url,
            )
            for doc in docs
        ]
        images = await asyncio.gather(*image_tasks) if image_tasks else []

        for index, doc in enumerate(docs):
            metadata = getattr(doc, "metadata", {}) or {}
            source = str(metadata.get("source", "unknown"))
            content = " ".join(str(getattr(doc, "page_content", "")).split())
            page = metadata.get("page") or metadata.get("page_number") or _page_from_source(source)
            pdf = get_pdf_url_from_source(source, base_url=base_url)
            evidences.append(
                {
                    "evidenceId": f"{source}#{page or ''}",
                    "source": source,
                    "page": page,
                    "image": images[index] if index < len(images) else "",
                    "pdf": pdf,
                    "content": content[:2000],
                    "excerpt": content[:500],
                    "relevance": _relevance_as_int(metadata.get("relevance_score", 0)),
                    "documentType": metadata.get("document_type"),
                    "matchMethod": metadata.get("code_index_match_level") or metadata.get("match_method"),
                }
            )

        time_cost = (datetime.now() - start_dt).total_seconds()
        main_logger.info(
            f"[{task_id}] SearchMaterialDocs completed. Results: {len(evidences)}, Time: {time_cost:.2f}s"
        )
        return {
            "info": "操作成功",
            "status": 1,
            "taskId": task_id,
            "data": {
                "query": question,
                "evidences": evidences,
                "sufficient": bool(evidences),
                "warnings": [] if evidences else ["未检索到可用于判断的资料"],
            },
        }
    except Exception as exc:
        main_logger.error(f"[{task_id}] SearchMaterialDocs failed: {exc}", exc_info=True)
        return {
            "info": f"Internal Server Error: {exc}",
            "status": 0,
            "taskId": task_id,
            "data": {
                "query": question,
                "evidences": [],
                "sufficient": False,
                "warnings": [str(exc)],
            },
        }


@app.get("/api/v1/tools", summary="外部工具清单")
async def list_external_tools(_=Depends(verify_api_key)):
    return {"info": "操作成功", "status": 1, "data": _tool_manifest()}


@app.get("/api/v1/toolManifest", summary="外部工具清单兼容路径")
async def tool_manifest(_=Depends(verify_api_key)):
    return {"info": "操作成功", "status": 1, "data": _tool_manifest()}


@app.get("/api/v1/gpuConfig", summary="查看当前 GPU/模型加载配置")
async def get_gpu_config(_=Depends(verify_api_key)):
    return {
        "info": "操作成功",
        "status": 1,
        "data": {
            "currentConfig": _current_gpu_config(),
            "torch": _torch_gpu_status(),
            "support": {
                "hotUpdateSupported": False,
                "embeddingMultiGpu": "supported_by_sentence_transformers_multi_process",
                "rerankerMultiGpu": "not_supported_by_current_cross_encoder_wrapper",
                "restartRequiredForChanges": True,
            },
        },
    }


@app.post("/api/v1/gpuConfig", summary="生成 GPU 并行部署配置")
async def plan_gpu_config(request: GpuConfigRequest, _=Depends(verify_api_key)):
    return {
        "info": "当前进程不能热切换 GPU；请按返回配置重启容器后生效",
        "status": 1,
        "data": {
            "currentConfig": _current_gpu_config(),
            "torch": _torch_gpu_status(),
            "plan": _gpu_config_plan(request),
        },
    }


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "rag-api-tz",
        "role": "external_tools",
        "recommended_agent_endpoint": "/api/v1/searchMaterialDocs",
        "tool_manifest": "/api/v1/tools",
    }


if __name__ == "__main__":
    print("Starting RAG retrieval API...")
    uvicorn.run(
        "main_stream:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        workers=1,
        log_level="info",
    )
