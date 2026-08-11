import io
import base64
from pathlib import Path
from pdf2image import convert_from_path
import re
import os
import asyncio
from functools import partial
from typing import Optional
from urllib.parse import quote

from rag.config import PDF_PATH, PROJECT_ROOT, PUBLIC_BASE_URL


STATIC_DIR = PROJECT_ROOT / "static"
STATIC_IMAGES_DIR = STATIC_DIR / "images"
STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

PDF_NAME_ALIASES = {
    "MS1-R系列伺服电机选型手册-CN-B02": "汇川电机",
    "sc01": "THK导轨",
}


def _parse_page_index(source_path: str) -> int:
    paper_index = str(source_path).split("/")[-1]
    match = re.search(r"output_(\d+)\.txt$", paper_index)
    if not match:
        raise ValueError("路径格式不符合预期，未找到 'output_<数字>.txt' 结构")
    return int(match.group(1))


def _pdf_path_from_source(source_path: str) -> str:
    parts = str(source_path).replace("\\", "/").split("/")
    if len(parts) < 2:
        return ""
    stem = parts[-2]
    pdf_dir = Path(PDF_PATH)
    candidates = [stem]
    alias = PDF_NAME_ALIASES.get(stem)
    if alias:
        candidates.append(alias)
    for candidate_stem in candidates:
        for suffix in (".pdf", ".PDF"):
            candidate = pdf_dir / f"{candidate_stem}{suffix}"
            if candidate.exists():
                return str(candidate)
    wanted = {item.casefold() for item in candidates}
    for candidate in pdf_dir.iterdir() if pdf_dir.exists() else []:
        if candidate.is_file() and candidate.suffix.casefold() == ".pdf" and candidate.stem.casefold() in wanted:
            return str(candidate)
    return ""


def _render_pdf_page(source_path: str, pdf_path: Optional[str] = None, dpi: int = 150):
    target_page_index = _parse_page_index(source_path)
    resolved_pdf_path = pdf_path or _pdf_path_from_source(source_path)
    if not resolved_pdf_path:
        raise ValueError(f"无法从来源路径推断 PDF 文件：{source_path}")

    pages = convert_from_path(
        resolved_pdf_path,
        first_page=target_page_index,
        last_page=target_page_index,
        dpi=dpi,
    )
    if not pages:
        raise ValueError(f"PDF 页面渲染为空：{resolved_pdf_path}#{target_page_index}")
    return pages[0], target_page_index, resolved_pdf_path


def _public_static_url(kind: str, filename: str, base_url: Optional[str] = None) -> str:
    encoded = quote(filename)
    public_base = PUBLIC_BASE_URL or str(base_url or "").strip().rstrip("/")
    path = f"/static/{kind}/{encoded}"
    if public_base:
        return f"{public_base}{path}"
    return path


def _public_image_url(filename: str, base_url: Optional[str] = None) -> str:
    return _public_static_url("images", filename, base_url)


def get_pdf_url_from_source(source_path: str, base_url: Optional[str] = None) -> str:
    pdf_path = _pdf_path_from_source(source_path)
    if not pdf_path:
        return ""
    return _public_static_url("pdf", Path(pdf_path).name, base_url)


def get_image_base64_from_pdf_page(json_path, pdf_path=None, save_format="JPEG", zoom=2.0):
    """
    根据 JSON 文件路径提取页码索引，然后从指定的 PDF 中提取对应页码的页面，
    将该页面渲染为图片并返回 Base64 编码。

    Args:
        json_path (str): JSON 文件的路径（用于解析页码索引）。
        pdf_path (str): 源 PDF 文件的路径。
        save_format (str): 输出图片格式 (默认 jpeg)。
        zoom (float): 渲染分辨率缩放因子 (2.0 表示 200% 分辨率，防止模糊)。

    Returns:
        str: Base64 编码的图片字符串（包含 data URI 前缀）。
    """

    pil_image, _, _ = _render_pdf_page(json_path, pdf_path)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=save_format, quality=85, optimize=True)
    img_bytes = buffer.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    mime_type = "image/jpeg" if save_format == "JPEG" else "image/png"
    return f"data:{mime_type};base64,{img_base64}"


def get_image_url_from_pdf_page(
    json_path: str,
    pdf_path: Optional[str] = None,
    save_format: str = "JPEG",
    zoom: float = 2.0,
    base_url: Optional[str] = None,
) -> str:
    """
    从 PDF 提取指定页面，保存为本地文件，并返回可访问的 HTTP URL。

    Args:
        json_path: 用于解析页码的 JSON/TXT 路径标识。
        pdf_path: PDF 文件绝对路径。
        save_format: 图片格式 JPEG/PNG。
        zoom/dpi: 渲染清晰度。

    Returns:
        str: 相对 URL (例如: /static/images/uuid.jpg)，如果失败返回空字符串。
    """
    try:
        pil_image, target_page_index, resolved_pdf_path = _render_pdf_page(json_path, pdf_path)

        file_ext = "jpg" if save_format == "JPEG" else "png"
        filename = f"{Path(resolved_pdf_path).stem}_{int(target_page_index)}.{file_ext}"
        filepath = STATIC_IMAGES_DIR / filename
        pil_image.save(filepath, format=save_format, quality=85, optimize=True)
        return _public_image_url(filename, base_url)

    except Exception as e:
        print(f"Error converting PDF page to image: {e}")
        return ""

async def process_doc_image(doc, base_url: Optional[str] = None):
    # 1. 提取分数 (防御性编程：兼容字符串或浮点数)
    raw_score = doc.metadata.get("relevance_score", "0")
    if isinstance(raw_score, str):
        # 如果是 "85%" 格式
        relevance = int(raw_score.rstrip('%') or "0")
    else:
        # 如果是浮点数 0.85，转换为百分比整数
        relevance = int(float(raw_score) * 100)

    source_path = doc.metadata.get("source", "unknown")
    # 2. 将耗时的 PDF->Image IO 操作放入线程池，避免阻塞 Event Loop
    loop = asyncio.get_event_loop()
    image_url = await loop.run_in_executor(
        None,
        partial(get_image_url_from_pdf_page, source_path, base_url=base_url),
    )
    pdf_url = get_pdf_url_from_source(str(source_path), base_url=base_url)

    return {
        "relevance": relevance,
        "source": str(source_path),
        "image": image_url,
        "pdf": pdf_url,
    }
