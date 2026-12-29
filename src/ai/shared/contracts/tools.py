"""Tool ownership vocabulary shared by answer and specialist execution units."""

from typing import Literal

ToolScope = Literal["shared", "agent", "system"]

__all__ = ["ToolScope"]
