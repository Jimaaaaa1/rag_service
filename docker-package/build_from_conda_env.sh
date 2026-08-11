#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

IMAGE_NAME="${IMAGE_NAME:-material-rag-service}"
VERSION="${VERSION:-1.0.3-conda}"
TAG="${TAG:-}"
DOCKERFILE="${DOCKERFILE:-docker-package/Dockerfile.conda-env}"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:24.04}"
APT_MIRROR="${APT_MIRROR:-}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-/home/zhd/anaconda3/envs/flash_attn_env}"
ENV_ARCHIVE="${ENV_ARCHIVE:-docker-package/flash_attn_env.tar.gz}"
NO_CACHE=0
PUSH=0
LOAD=0
SAVE_TAR=""
REPACK_ENV=0

usage() {
  cat <<'USAGE'
Usage:
  docker-package/build_from_conda_env.sh [options]

Options:
  -t, --tag TAG              Image tag, default: material-rag-service:1.0.3-conda
      --base-image IMAGE     Small Linux base image, default: ubuntu:24.04
      --apt-mirror URL       Ubuntu apt mirror, for example https://mirrors.tuna.tsinghua.edu.cn/ubuntu
      --conda-env PATH       Existing conda env path, default: /home/zhd/anaconda3/envs/flash_attn_env
      --archive PATH         Conda env archive path, default: docker-package/flash_attn_env.tar.gz
      --repack-env           Recreate the conda env archive even if it already exists
      --no-cache             Disable Docker build cache
      --load                 Pass --load to docker buildx build
      --push                 Push image after build
      --save PATH            Save the built image to a tar file with docker save
  -h, --help                Show this help

Examples:
  docker-package/build_from_conda_env.sh --save material-rag-service-1.0.3-conda.tar
  docker-package/build_from_conda_env.sh --apt-mirror https://mirrors.tuna.tsinghua.edu.cn/ubuntu
  docker-package/build_from_conda_env.sh --base-image registry.example.com/base/ubuntu:24.04
USAGE
}

log() {
  printf '[build-rag-conda-image] %s\n' "$*"
}

warn() {
  printf '[build-rag-conda-image][warn] %s\n' "$*" >&2
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'missing required command: %s\n' "$1" >&2
    exit 1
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
  if [[ ! -d "$CONDA_ENV_PATH" ]]; then
    printf 'conda env path not found: %s\n' "$CONDA_ENV_PATH" >&2
    exit 1
  fi
}

pack_env() {
  if [[ -f "$ENV_ARCHIVE" && "$REPACK_ENV" -eq 0 ]]; then
    log "Using existing env archive: $ENV_ARCHIVE"
    return
  fi

  mkdir -p "$(dirname "$ENV_ARCHIVE")"
  local env_size
  env_size="$(du -sh "$CONDA_ENV_PATH" | awk '{print $1}')"
  warn "Packing conda env snapshot from $CONDA_ENV_PATH ($env_size). This can take several minutes and creates a large image."
  warn "The archive preserves the original path inside the container to avoid breaking binary/script references."

  local rel_path="${CONDA_ENV_PATH#/}"
  tar \
    --exclude='*/__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    -C / \
    -czf "$ENV_ARCHIVE" \
    "$rel_path"
}

build_image() {
  local builder_args=(build -f "$DOCKERFILE" -t "$TAG")
  local push_after_build=0

  if docker buildx version >/dev/null 2>&1; then
    builder_args=(buildx build -f "$DOCKERFILE" -t "$TAG")
    [[ "$NO_CACHE" -eq 1 ]] && builder_args+=(--no-cache)
    if [[ "$PUSH" -eq 1 && "$LOAD" -eq 0 && -z "$SAVE_TAR" ]]; then
      builder_args+=(--push)
    else
      builder_args+=(--load)
      [[ "$PUSH" -eq 1 ]] && push_after_build=1
    fi
  else
    [[ "$NO_CACHE" -eq 1 ]] && builder_args+=(--no-cache)
    [[ "$PUSH" -eq 1 ]] && push_after_build=1
  fi

  builder_args+=(
    --build-arg "BASE_IMAGE=$BASE_IMAGE"
    --build-arg "APT_MIRROR=$APT_MIRROR"
    --build-arg "CONDA_ENV_PATH=$CONDA_ENV_PATH"
    .
  )

  log "Building $TAG from $BASE_IMAGE with conda env snapshot"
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

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--tag)
      TAG="$2"
      shift 2
      ;;
    --base-image)
      BASE_IMAGE="$2"
      shift 2
      ;;
    --apt-mirror)
      APT_MIRROR="$2"
      shift 2
      ;;
    --conda-env)
      CONDA_ENV_PATH="$2"
      shift 2
      ;;
    --archive)
      ENV_ARCHIVE="$2"
      shift 2
      ;;
    --repack-env)
      REPACK_ENV=1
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
require_cmd tar
check_context

if [[ -z "$TAG" ]]; then
  TAG="${IMAGE_NAME}:${VERSION}"
fi

pack_env
build_image

log "Done: $TAG"
