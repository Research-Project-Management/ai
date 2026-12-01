"""Contracts and configuration value objects for the `rag_agent` reasoning workflow."""

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.run_control import RunUsage

ABSTENTION_RESPONSE: Final[str] = (
    "Không tìm thấy thông tin phù hợp trong tài liệu của Space hiện tại để trả lời chính xác câu hỏi này."
)


class RagAgentConfig(BaseModel):
    """Immutable bounded configuration for the Corrective RAG subgraph."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=2, ge=1, le=3)
    max_queries: int = Field(default=3, ge=1, le=4)
    min_passages: int = Field(default=1, ge=1)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    enable_semantic_grading: bool = Field(default=False)
    enable_adaptive_routing: bool = Field(default=False)
    enable_faithfulness_check: bool = Field(default=False)
    max_grade_passages: int = Field(default=5, ge=1, le=10)
    max_merged_passages: int = Field(default=10, ge=1, le=20)


class VerifyResult(BaseModel):
    """Structured faithfulness verification verdict for a generated answer."""

    model_config = ConfigDict(frozen=True)

    faithful: bool
    answer: str
    issues: tuple[str, ...] = ()
    usage: RunUsage = Field(default_factory=RunUsage)


class GradeResult(BaseModel):
    """Structured evidence sufficiency verdict produced by an EvidenceGrader."""

    model_config = ConfigDict(frozen=True)

    sufficient: bool
    missing: str = ""
    follow_up_queries: tuple[str, ...] = ()
    usage: RunUsage = Field(default_factory=RunUsage)


class QueryTransformResult(BaseModel):
    """Structured query rewrite and bilingual expansion plan."""

    model_config = ConfigDict(frozen=True)

    standalone_query: str = Field(..., min_length=1)
    search_queries: tuple[str, ...] = ()
