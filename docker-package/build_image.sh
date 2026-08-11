#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

IMAGE_NAME="${IMAGE_NAME:-material-rag-service}"
VERSION="${VERSION:-1.0.3}"
TAG="${TAG:-}"
DOCKERFILE="${DOCKERFILE:-docker-package/Dockerfile}"
PLATFORM="${PLATFORM:-}"
BASE_IMAGE="${BASE_IMAGE:-pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime}"
INSTALL_FLASH_ATTN=0
NO_CACHE=0
PUSH=0
LOAD=0
SMOKE_TEST=0
SAVE_TAR=""
ENV_FILE=""
MODELS_DIR=""
VECTORSTORE_DIR=""
PDF_DIR=""
IMAGES_DIR=""
SMOKE_CID=""

usage() {
  cat <<'USAGE'
Usage:
  docker-package/build_image.sh [options]

Options:
  -t, --tag TAG                 Image tag, default: material-rag-service:1.0.3
      --image-name NAME         Image name used when --tag is not set
  -f, --file Dockerfile         Dockerfile path, default: docker-package/Dockerfile
      --platform PLATFORM       Build platform, for example linux/amd64
      --base-image IMAGE        CUDA/PyTorch base image
      --install-flash-attn      Install wheels/flash_attn*.whl during build
      --no-cache                Disable Docker build cache
      --load                    Pass --load to docker buildx build
      --push                    Push image after build
      --save PATH               Save the built image to a tar file with docker save
      --env-file PATH           Env file used by --smoke-test
      --smoke-test              Start the image and check /health
      --models-dir PATH         Host model root mounted to /models for --smoke-test
      --vectorstore-dir PATH    Host FAISS dir mounted to /app/vectorstore/all_complete for --smoke-test
      --pdf-dir PATH            Host PDF dir mounted to /app/static/pdf for --smoke-test
      --images-dir PATH         Host images dir mounted to /app/static/images for --smoke-test
  -h, --help                   Show this help

Examples:
  docker-package/build_image.sh
  docker-package/build_image.sh --tag material-rag-service:1.0.3 --save material-rag-service-1.0.3.tar
  docker-package/build_image.sh --install-flash-attn
  docker-package/build_image.sh --smoke-test --env-file .env --models-dir /home/zhd/Models
USAGE
}

log() {
  printf '[build-rag-image] %s\n' "$*"
}

warn() {
  printf '[build-rag-image][warn] %s\n' "$*" >&2
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'missing required command: %s\n' "$1" >&2
    exit 1
  fi
}

abs_path() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$ROOT_DIR" "$path"
  fi
}

check_context() {
  if [[ ! -f "$DOCKERFILE" ]]; then
    printf 'Dockerfile not found: %s\n' "$DOCKERFILE" >&2
    exit 1
  fi
  if [[ ! -f main_stream.py || ! -d app || ! -d rag || ! -d logger ]]; then
    printf 'run this script from the rag_api_tz project root\n' >&2
    exit 1
  fi
  if [[ ! -f docker-package/requirements-runtime.txt ]]; then
    printf 'missing docker-package/requirements-runtime.txt\n' >&2
    exit 1
  fi
}

check_dependency_policy() {
  if grep -Eq 'file:///|/home/|/Users/|[A-Za-z]:\\' requirements.txt; then
    warn "requirements.txt contains local machine paths. The Docker image uses docker-package/requirements-runtime.txt instead."
  fi
  if [[ "$INSTALL_FLASH_ATTN" -eq 1 ]]; then
    if ! compgen -G "wheels/flash_attn*.whl" >/dev/null; then
      printf 'no wheels/flash_attn*.whl found; cannot use --install-flash-attn\n' >&2
      exit 1
    fi
    warn "Installing flash-attn from wheels/. Ensure the wheel matches the container Python, CUDA, PyTorch, and ABI."
  else
    log "flash-attn is not installed by default; current service code does not import it directly."
  fi
}

check_large_context_sources() {
  local static_size vectorstore_size
  static_size="$(du -sh static 2>/dev/null | awk '{print $1}' || true)"
  vectorstore_size="$(du -sh vectorstore 2>/dev/null | awk '{print $1}' || true)"
  if [[ -n "$static_size" ]]; then
    log "static/ size is $static_size and is excluded from the Docker build context; mount it at runtime."
  fi
  if [[ -n "$vectorstore_size" ]]; then
    log "vectorstore/ size is $vectorstore_size and is excluded from the Docker build context; mount it at runtime."
  fi
}

build_image() {
  local builder_args=(build -f "$DOCKERFILE" -t "$TAG")
  local push_after_build=0

  if docker buildx version >/dev/null 2>&1; then
    builder_args=(buildx build -f "$DOCKERFILE" -t "$TAG")
    [[ -n "$PLATFORM" ]] && builder_args+=(--platform "$PLATFORM")
    [[ "$NO_CACHE" -eq 1 ]] && builder_args+=(--no-cache)
    if [[ "$PUSH" -eq 1 && "$LOAD" -eq 0 && -z "$SAVE_TAR" && "$SMOKE_TEST" -eq 0 ]]; then
      builder_args+=(--push)
    else
      builder_args+=(--load)
      [[ "$PUSH" -eq 1 ]] && push_after_build=1
    fi
  else
    [[ -n "$PLATFORM" ]] && warn "docker buildx is unavailable; ignoring --platform=$PLATFORM"
    [[ "$NO_CACHE" -eq 1 ]] && builder_args+=(--no-cache)
    [[ "$PUSH" -eq 1 ]] && push_after_build=1
  fi

  builder_args+=(
    --build-arg "BASE_IMAGE=$BASE_IMAGE"
    --build-arg "INSTALL_FLASH_ATTN=$INSTALL_FLASH_ATTN"
    .
  )

  log "Building $TAG from $BASE_IMAGE"
  docker "${builder_args[@]}"

  if [[ "$push_after_build" -eq 1 ]]; then
    log "Pushing $TAG"
    docker push "$TAG"
  fi

  if [[ -n "$SAVE_TAR" ]]; then
    log "Saving image to $SAVE_TAR"
    docker save -o "$SAVE_TAR" "$TAG"
  fi
}

smoke_test() {
  local run_args=(run -d --rm)

  if [[ -n "$ENV_FILE" ]]; then
    if [[ ! -f "$ENV_FILE" ]]; then
      printf 'env file not found: %s\n' "$ENV_FILE" >&2
      exit 1
    fi
    run_args+=(--env-file "$ENV_FILE")
  fi

  if docker info 2>/dev/null | grep -qi 'Runtimes:.*nvidia'; then
    run_args+=(--gpus all)
  else
    warn "Docker nvidia runtime was not detected. Smoke test may run on CPU or fail if GPU-only dependencies are required."
  fi

  MODELS_DIR="${MODELS_DIR:-/home/zhd/Models}"
  VECTORSTORE_DIR="${VECTORSTORE_DIR:-$ROOT_DIR/vectorstore/all_complete}"
  PDF_DIR="${PDF_DIR:-$ROOT_DIR/static/pdf}"
  IMAGES_DIR="${IMAGES_DIR:-$ROOT_DIR/static/images}"

  for path in "$MODELS_DIR" "$VECTORSTORE_DIR" "$PDF_DIR"; do
    if [[ ! -e "$path" ]]; then
      printf 'required smoke-test path not found: %s\n' "$path" >&2
      exit 1
    fi
  done
  mkdir -p "$IMAGES_DIR"

  run_args+=(
    -e API_KEYS=smoke-test-key
    -e DB_FAISS_PATH=/app/vectorstore/all_complete
    -e PDF_PATH=/app/static/pdf
    -e EMBEDDING_MODEL_NAME=/models/bge-m3
    -e RERANKER_MODEL_NAME=/models/bge-reranker-base
    -v "$(abs_path "$MODELS_DIR"):/models:ro"
    -v "$(abs_path "$VECTORSTORE_DIR"):/app/vectorstore/all_complete:ro"
    -v "$(abs_path "$PDF_DIR"):/app/static/pdf:ro"
    -v "$(abs_path "$IMAGES_DIR"):/app/static/images"
    "$TAG"
  )

  log "Starting smoke-test container"
  SMOKE_CID="$(docker "${run_args[@]}")"
  trap '[[ -n "${SMOKE_CID:-}" ]] && docker rm -f "$SMOKE_CID" >/dev/null 2>&1 || true' EXIT

  local ok=0
  for _ in $(seq 1 120); do
    if docker exec "$SMOKE_CID" python - <<'PY' >/dev/null 2>&1
import urllib.request
urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).read()
PY
    then
      ok=1
      break
    fi
    sleep 1
  done

  if [[ "$ok" -ne 1 ]]; then
    docker logs "$SMOKE_CID" >&2 || true
    printf 'smoke test failed\n' >&2
    exit 1
  fi

  log "Smoke test passed"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--tag)
      TAG="$2"
      shift 2
      ;;
    --image-name)
      IMAGE_NAME="$2"
      shift 2
      ;;
    -f|--file)
      DOCKERFILE="$2"
      shift 2
      ;;
    --platform)
      PLATFORM="$2"
      shift 2
      ;;
    --base-image)
      BASE_IMAGE="$2"
      shift 2
      ;;
    --install-flash-attn)
      INSTALL_FLASH_ATTN=1
      shift
      ;;
    --no-cache)
      NO_CACHE=1
      shift
      ;;
    --load)
      LOAD=1
      shift
      ;;
    --push)
      PUSH=1
      shift
      ;;
    --save)
      SAVE_TAR="$2"
      shift 2
      ;;
    --env-file)
      ENV_FILE="$2"
      shift 2
      ;;
    --smoke-test)
      SMOKE_TEST=1
      shift
      ;;
    --models-dir)
      MODELS_DIR="$2"
      shift 2
      ;;
    --vectorstore-dir)
      VECTORSTORE_DIR="$2"
      shift 2
      ;;
    --pdf-dir)
      PDF_DIR="$2"
      shift 2
      ;;
    --images-dir)
      IMAGES_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'unknown option: %s\n' "$1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

require_cmd docker
check_context

if [[ -z "$TAG" ]]; then
  TAG="${IMAGE_NAME}:${VERSION}"
fi

check_dependency_policy
check_large_context_sources
build_image

if [[ "$SMOKE_TEST" -eq 1 ]]; then
  smoke_test
fi

log "Done: $TAG"
