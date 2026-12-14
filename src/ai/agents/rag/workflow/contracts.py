"""Contracts and configuration value objects for the `rag_agent` reasoning workflow."""

from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.contracts.run_control import RunUsage

CragConfidence = Literal["correct", "ambiguous", "incorrect"]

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
    enable_adaptive_faithfulness: bool = Field(default=True)
    crag_correct_score: float = Field(default=0.45, ge=0.0, le=1.0)
    crag_incorrect_score: float = Field(default=0.18, ge=0.0, le=1.0)
    max_grade_passages: int = Field(default=5, ge=1, le=10)
    max_merged_passages: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_crag_thresholds(self) -> Self:
        if self.crag_incorrect_score > self.crag_correct_score:
            raise ValueError("crag_incorrect_score must be <= crag_correct_score")
        return self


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
    confidence: CragConfidence | None = None
    missing: str = ""
    follow_up_queries: tuple[str, ...] = ()
    usage: RunUsage = Field(default_factory=RunUsage)

    @property
    def effective_confidence(self) -> CragConfidence:
        """Resolve canonical 3-band CRAG confidence (`correct`, `ambiguous`, `incorrect`)."""
        if self.confidence is not None:
            return self.confidence
        return "correct" if self.sufficient else "ambiguous"


class QueryPreparationResult(BaseModel):
    """Structured query rewrite and bilingual expansion plan."""

    model_config = ConfigDict(frozen=True)

    standalone_query: str = Field(..., min_length=1)
    search_queries: tuple[str, ...] = ()
