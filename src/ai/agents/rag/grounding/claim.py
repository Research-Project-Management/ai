"""Claims made by a RAG answer and requiring source support."""

from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    """One independently verifiable statement in a generated answer."""

    model_config = ConfigDict(frozen=True)

    claim_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    citation_indices: tuple[int, ...] = ()
