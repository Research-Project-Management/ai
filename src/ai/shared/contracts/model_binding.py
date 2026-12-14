"""Secret-free model selection decision passed between request policy and execution."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

ModelSource = Literal["platform", "byok"]
ModelBindingRole = Literal["response", "utility", "control", "specialist"]


class ResolvedModelBinding(BaseModel):
    """Immutable, non-secret decision describing the model a request may use."""

    model_config = ConfigDict(frozen=True)

    source: ModelSource
    role: ModelBindingRole
    model: str
    provider: str
    catalog_id: str | None = None
    credential_id: str | None = None
    context_window: int = 128_000
    user_selected: bool = False


__all__ = ["ModelBindingRole", "ModelSource", "ResolvedModelBinding"]
