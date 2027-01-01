"""Immutable workflow contracts and defaults for `web_search_agent`."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.config.web_search import WebSearchConfig
from ai.shared.contracts.run_control import RunUsage

WEB_ABSTENTION_RESPONSE: Final[str] = (
    "Không tìm thấy đủ nguồn công khai hoặc học thuật đáng tin cậy đã xác thực cho truy vấn này."
)

SearchMode = Literal["direct_url", "scholar", "web", "hybrid"]
VALID_MODES: Final[frozenset[str]] = frozenset({"direct_url", "scholar", "web", "hybrid"})


class SearchPlan(BaseModel):
    """Structured query decomposition and channel routing output."""

    model_config = ConfigDict(frozen=True)

    standalone_query: str = Field(..., min_length=1)
    mode: SearchMode = "hybrid"
    sub_queries: tuple[str, ...] = ()


class WebSearchAgentConfig(WebSearchConfig):
    """Canonical web-search configuration view used by the workflow.

    Provider and workflow limits are resolved by ``WebSearchConfig`` at the
    composition root; this type does not redefine them.
    """


class CoverageVerdict(BaseModel):
    """Structured web coverage verdict produced by a CoverageGrader."""

    model_config = ConfigDict(frozen=True)

    sufficient: bool
    missing: str = ""
    follow_up_queries: tuple[str, ...] = ()
    usage: RunUsage = Field(default_factory=RunUsage)
