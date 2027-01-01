"""Generic tool registry shared by tool-using agents."""

from __future__ import annotations

import types
from collections.abc import Iterable
from typing import (
    Annotated,
    Any,
    Literal,
    Protocol,
    Self,
    Union,
    cast,
    get_args,
    get_origin,
)

from pydantic import BaseModel


class ToolSpec(Protocol):
    """Structural view of a tool spec shared across registry, gate, and executor."""

    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def risk_tier(self) -> str: ...
    @property
    def idempotent(self) -> bool: ...
    @property
    def args_schema(self) -> type[BaseModel]: ...


def _format_type_annotation(tp: Any) -> str:
    if tp is None or tp is type(None):
        return "None"
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is Annotated and args:
        return _format_type_annotation(args[0])
    if origin is Literal:
        return "Literal[" + ", ".join(repr(a) for a in args) + "]"
    if origin in (Union, types.UnionType):
        return " | ".join(_format_type_annotation(a) for a in args)
    if origin is not None:
        origin_name = getattr(origin, "__name__", str(origin)).replace("typing.", "")
        if args:
            return f"{origin_name}[{', '.join(_format_type_annotation(a) for a in args)}]"
        return origin_name
    if isinstance(tp, type):
        return tp.__name__
    return str(tp).replace("typing.", "")


def format_args_hint(schema_cls: type[BaseModel]) -> str:
    """Render `field*: type` hints for planner catalogs (`*` marks required fields)."""
    parts: list[str] = []
    for field_name, field_info in schema_cls.model_fields.items():
        req = "*" if field_info.is_required() else ""
        ann = _format_type_annotation(field_info.annotation)
        parts.append(f"{field_name}{req}: {ann}")
    return ", ".join(parts) if parts else "(no args)"


class ToolRegistry[S: ToolSpec]:
    """Ordered, duplicate-checked catalog of tool specs used for planning and policy gates."""

    label: str = "tool"

    def __init__(self, specs: Iterable[S] = ()) -> None:
        ordered: list[S] = []
        by_name: dict[str, S] = {}
        for spec in specs:
            if spec.name in by_name:
                raise ValueError(f"Duplicate {self.label} tool: {spec.name}")
            ordered.append(spec)
            by_name[spec.name] = spec
        self._specs: tuple[S, ...] = tuple(ordered)
        self._by_name: dict[str, S] = by_name

    @property
    def specs(self) -> tuple[S, ...]:
        return self._specs

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._by_name)

    def get(self, name: str) -> S | None:
        return self._by_name.get(name)

    def visible_for(self, *, owner: str | None, include_shared: bool = True) -> tuple[S, ...]:
        """Return tools visible to one execution owner in O(N)."""
        visible: list[S] = []
        for spec in self._specs:
            scope = getattr(spec, "scope", "agent")
            tool_owner = getattr(spec, "owner", None)
            if scope == "system":
                continue
            if scope == "shared" and include_shared:
                visible.append(spec)
            elif scope == "agent" and tool_owner == owner:
                visible.append(spec)
        return tuple(visible)

    def with_tools(self, tools: Iterable[ToolSpec]) -> Self:
        """Return a new registry adding non-colliding shared tools (local tools take precedence)."""
        extras = [t for t in tools if t.name not in self._by_name]
        if not extras:
            return self
        merged = type(self)(cast(Iterable[S], [*self._specs, *extras]))
        merged.label = self.label
        return merged

    def format_catalog(self) -> str:
        return "\n".join(
            f"- `{s.name}` [{s.risk_tier}] ({format_args_hint(s.args_schema)}): {s.description}"
            for s in self._specs
        )

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Convert all registered specs into OpenAI function-calling tool schemas."""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.args_schema.model_json_schema(),
                },
            }
            for s in self._specs
        ]
