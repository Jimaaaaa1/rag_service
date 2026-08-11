import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(path: Path, override: bool = False) -> None:
        if not path.exists():
            return
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key:
                if override:
                    os.environ[key] = value
                else:
                    os.environ.setdefault(key, value)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _project_path(value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())


DB_FAISS_PATH = _project_path(os.getenv("DB_FAISS_PATH", "./vectorstore/all_complete"))
MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "/home/zhd/Models/bge-m3")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "/home/zhd/Models/bge-reranker-base")
PDF_PATH = _project_path(os.getenv("PDF_PATH", "./static/pdf"))
MATERIAL_SEARCH_MAX_TOP_K = int(os.getenv("MATERIAL_SEARCH_MAX_TOP_K", "3"))
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")

RETRIEVAL_GPU_IDS = _split_csv(os.getenv("RETRIEVAL_GPU_IDS", ""))
if RETRIEVAL_GPU_IDS and not os.getenv("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(RETRIEVAL_GPU_IDS)

EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").strip().lower()
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "auto").strip().lower()
EMBEDDING_MULTI_PROCESS = _env_bool("EMBEDDING_MULTI_PROCESS", False)
