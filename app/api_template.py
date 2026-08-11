from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class SearchMaterialDocsRequest(BaseModel):
    """Agent-facing retrieval request."""

    query: Optional[str] = Field(default=None, min_length=1, max_length=2000, description="检索问题")
    question: Optional[str] = Field(default=None, min_length=1, max_length=2000, description="检索问题兼容字段")
    topK: int = Field(default=5, ge=1, le=20, description="返回证据数量")

    @model_validator(mode="after")
    def require_query_or_question(self):
        if not (self.query or self.question):
            raise ValueError("query or question is required")
        return self

    @property
    def retrieval_question(self) -> str:
        return str(self.query or self.question or "").strip()


class GpuConfigRequest(BaseModel):
    gpuCount: Optional[int] = Field(default=None, ge=0, description="期望使用的 GPU 数量")
    gpuIds: Optional[List[str]] = Field(default=None, description="期望使用的宿主机 GPU ID，如 ['0', '1']")
    embeddingMultiProcess: Optional[bool] = Field(
        default=None,
        description="是否启用 sentence-transformers 多进程 embedding",
    )
