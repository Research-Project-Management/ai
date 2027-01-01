"""Contracts and configuration value objects for the `rag_agent` reasoning workflow."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.config.rag import RagConfig
from ai.shared.contracts.run_control import RunUsage

CragConfidence = Literal["correct", "ambiguous", "incorrect"]

ABSTENTION_RESPONSE: Final[str] = (
    "Không tìm thấy thông tin phù hợp trong tài liệu của Space hiện tại để trả lời chính xác câu hỏi này."
)


class RagAgentConfig(RagConfig):
    """Canonical RAG configuration view used by the workflow.

    The environment-backed ``RagConfig`` owns these values. This name remains
    only as the workflow type boundary; it has no second set of defaults.
    """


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
