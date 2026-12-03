"""Pure LLM Gateway factory with role tiering, Round-Robin Key Pool, BYOK override, and Fallback."""

import asyncio
import itertools
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Literal

from langchain_core.runnables import RunnableWithFallbacks
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.override import (
    LLMOverride,
    bind_llm_override,
    get_llm_override,
    is_safe_llm_base_url,
    parse_llm_override,
)
from ai.shared.llm.proxy import ChatRunnable, _MeteredProxyRunnable
from ai.shared.resilience.observability import LLMCallMetrics

ModelRole = Literal["default", "fast", "router", "agent"]

_DEFAULT_HEADERS = {"User-Agent": "AI-Service/0.1"}
_BYOK_CLIENT_CACHE_CAPACITY = 64


def _iter_close_targets(root: Any) -> list[Any]:
    """Collect leaf runnables, unwrapping `RunnableWithFallbacks` without duplicates or cycles."""
    targets: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [root]
    while stack:
        curr = stack.pop()
        if curr is None or id(curr) in seen:
            continue
        seen.add(id(curr))
        if isinstance(curr, RunnableWithFallbacks):
            stack.append(curr.runnable)
            stack.extend(curr.fallbacks)
            continue
        targets.append(curr)
    return targets


def _schedule_close_chat_runnable(
    runnable: Any,
    *,
    task_registry: set[asyncio.Task[Any]] | None = None,
) -> None:
    """Best-effort cleanup of sync/async HTTP clients owned by an evicted or closed runnable."""
    targets = _iter_close_targets(runnable)
    for target in targets:
        for attr in ("root_client", "http_client"):
            sync_client = getattr(target, attr, None)
            close_fn = getattr(sync_client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (OSError, RuntimeError):
                    # Evicted sync client may already be closed during teardown.
                    pass

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop (e.g. synchronous teardown); skip async close scheduling.
        return

    active_registry = task_registry if task_registry is not None else set()
    for target in targets:
        for attr in ("root_async_client", "http_async_client"):
            async_client = getattr(target, attr, None)
            aclose_fn = getattr(async_client, "aclose", None)
            if callable(aclose_fn):
                coro = aclose_fn()
                if asyncio.iscoroutine(coro):
                    task = loop.create_task(coro)
                    active_registry.add(task)
                    task.add_done_callback(active_registry.discard)
_BOUND_CACHE_CAPACITY = 64


class ContextAwareChatRunnable(_MeteredProxyRunnable):
    """Transparent proxy with per-request key-pool rotation and ContextVar BYOK routing."""

    def __init__(
        self,
        platform_runnable: ChatRunnable,
        *,
        config: LLMConfig,
        role: ModelRole,
        model: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        metrics: LLMCallMetrics | None = None,
        platform_pool: Sequence[ChatRunnable] | None = None,
    ) -> None:
        super().__init__()
        self._platform = platform_runnable
        self._config = config
        self._role: ModelRole = role
        self._model = model
        self._temperature = temperature
        self._timeout = timeout
        self._metrics = metrics
        self._byok_cache: OrderedDict[tuple[str, str, str], ChatRunnable] = OrderedDict()
        self._close_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._rr_counter = itertools.count()
        self._sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(config.max_concurrent_requests)
            if config.max_concurrent_requests > 0
            else None
        )
        self._cooldown_until: dict[int, float] = {}
        self._platform_pool: tuple[ChatRunnable, ...] = self._init_platform_pool(
            platform_runnable,
            platform_pool,
        )

    def _concurrency_semaphore(self) -> asyncio.Semaphore | None:
        return self._sem

    def _on_rate_limit(self, target: ChatRunnable, *, cooldown_seconds: float = 20.0) -> None:
        for idx, candidate in enumerate(self._platform_pool):
            if candidate is target:
                self._cooldown_until[idx] = time.monotonic() + cooldown_seconds
                return

    def _init_platform_pool(
        self,
        platform_runnable: ChatRunnable,
        explicit_pool: Sequence[ChatRunnable] | None,
    ) -> tuple[ChatRunnable, ...]:
        if explicit_pool:
            return tuple(explicit_pool)
        key_pool = self._config.role_api_key_pool(self._role)
        if len(key_pool) <= 1:
            return (platform_runnable,)
        primary = getattr(platform_runnable, "runnable", platform_runnable)
        primary_key = getattr(primary, "openai_api_key", None)
        if not isinstance(primary_key, SecretStr):
            return (platform_runnable,)
        raw_primary = primary_key.get_secret_value()
        raw_keys = [k.get_secret_value() for k in key_pool]
        if raw_primary not in raw_keys:
            return (platform_runnable,)
        start_idx = raw_keys.index(raw_primary)
        existing_fallbacks = list(getattr(platform_runnable, "fallbacks", ()))
        n_keys = len(key_pool)
        # Reuse already-constructed ChatOpenAI instances in O(K) instead of O(K^2).
        if len(existing_fallbacks) >= n_keys - 1:
            key_clients: list[ChatRunnable] = [primary, *existing_fallbacks[: n_keys - 1]]
            provider_fallbacks = existing_fallbacks[n_keys - 1 :]
            pool: list[ChatRunnable] = [platform_runnable]
            for offset in range(1, n_keys):
                rot_primary = key_clients[offset]
                rot_fallbacks = [
                    *key_clients[offset + 1 :],
                    *key_clients[:offset],
                    *provider_fallbacks,
                ]
                pool.append(
                    rot_primary.with_fallbacks(rot_fallbacks) if rot_fallbacks else rot_primary
                )
            return tuple(pool)

        pool = [platform_runnable]
        for offset in range(1, n_keys):
            key_idx = (start_idx + offset) % n_keys
            pool.append(
                build_chat_model(
                    self._config,
                    role=self._role,
                    model=self._model,
                    temperature=self._temperature,
                    timeout=self._timeout,
                    key_index=key_idx,
                )
            )
        return tuple(pool)

    @property
    def runnable(self) -> Any:
        return getattr(self._platform, "runnable", self._platform)

    @property
    def fallbacks(self) -> list[Any]:
        return list(getattr(self._platform, "fallbacks", ()))

    def _active_override(self) -> LLMOverride | None:
        return get_llm_override() if self._role != "router" else None

    def _active_target_with_key(self) -> tuple[tuple[Any, ...], ChatRunnable]:
        override = self._active_override()
        if override is not None:
            raw_key = override.api_key.get_secret_value().strip()
            if raw_key:
                cache_key = (raw_key, override.model.strip(), override.base_url.strip())
                cached = self._byok_cache.get(cache_key)
                if cached is not None:
                    self._byok_cache.move_to_end(cache_key)
                    return ("byok", *cache_key), cached
                built = build_chat_model(
                    self._config,
                    role=self._role,
                    model=self._model,
                    temperature=self._temperature,
                    timeout=self._timeout,
                    override=override,
                )
                self._byok_cache[cache_key] = built
                if len(self._byok_cache) > _BYOK_CLIENT_CACHE_CAPACITY:
                    _, evicted = self._byok_cache.popitem(last=False)
                    _schedule_close_chat_runnable(evicted, task_registry=self._close_tasks)
                return ("byok", *cache_key), built
        if len(self._platform_pool) == 1:
            return ("pool", 0), self._platform_pool[0]
        now = time.monotonic()
        pool_size = len(self._platform_pool)
        start_idx = next(self._rr_counter) % pool_size
        for offset in range(pool_size):
            idx = (start_idx + offset) % pool_size
            if self._cooldown_until.get(idx, 0.0) <= now:
                return ("pool", idx), self._platform_pool[idx]
        best_idx = min(range(pool_size), key=lambda i: self._cooldown_until.get(i, 0.0))
        return ("pool", best_idx), self._platform_pool[best_idx]

    def _active_target(self) -> ChatRunnable:
        _, target = self._active_target_with_key()
        return target

    def _resolve_metric_model_name(self, response: Any = None) -> str:
        if response is not None:
            meta = getattr(response, "response_metadata", None)
            if isinstance(meta, dict):
                reported = str(meta.get("model_name") or "").strip()
                if reported:
                    return reported
        override = self._active_override()
        override_model = override.model.strip() if override is not None else ""
        return _resolve_model(self._config, self._role, override_model or self._model)

    def _record_metric(
        self,
        *,
        start: float,
        ok: bool,
        response: Any = None,
        in_tokens: int = 0,
        out_tokens: int = 0,
    ) -> None:
        if self._metrics is None:
            return
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        model_name = self._resolve_metric_model_name(response)
        self._metrics.record_call(
            self._role,
            model_name,
            latency_ms=elapsed_ms,
            ok=ok,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
        )

    def _resolve_target(self) -> ChatRunnable:
        return self._active_target()

    async def aclose(self) -> None:
        """Close cached BYOK clients, platform pool clients, and drain pending close tasks."""
        if not self._closed:
            self._closed = True
            while self._byok_cache:
                _, evicted = self._byok_cache.popitem(last=False)
                _schedule_close_chat_runnable(evicted, task_registry=self._close_tasks)
            for runnable in self._platform_pool:
                _schedule_close_chat_runnable(runnable, task_registry=self._close_tasks)
        if self._close_tasks:
            pending = list(self._close_tasks)
            self._close_tasks.clear()
            await asyncio.gather(*pending, return_exceptions=True)

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> ChatRunnable:
        """Return a context-aware runnable that binds `tools` on the active target (including fallbacks)."""
        bind_kwargs = dict(kwargs)
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        frozen_tools = tuple(tools)
        return _BoundContextAwareRunnable(
            self,
            lambda target: _bind_target_tools(target, frozen_tools, **bind_kwargs),
        )


def _bind_target_tools(
    target: Any,
    tools: Sequence[Any],
    **kwargs: Any,
) -> ChatRunnable:
    bind_fn = getattr(target, "bind_tools", None)
    if callable(bind_fn):
        bound: Any = bind_fn(tools, **kwargs)
        return bound
    primary = getattr(target, "runnable", None)
    fallbacks = getattr(target, "fallbacks", None)
    if primary is not None and fallbacks is not None:
        bound_primary = _bind_target_tools(primary, tools, **kwargs)
        bound_fallbacks = [_bind_target_tools(fb, tools, **kwargs) for fb in fallbacks]
        return bound_primary.with_fallbacks(bound_fallbacks)
    raise TypeError(f"{type(target).__name__} does not support bind_tools()")


class _BoundContextAwareRunnable(_MeteredProxyRunnable):
    """Proxy returned by `ContextAwareChatRunnable.bind_tools`."""

    def __init__(
        self,
        parent: ContextAwareChatRunnable,
        binder: Callable[[ChatRunnable], ChatRunnable],
    ) -> None:
        super().__init__()
        self._parent = parent
        self._model = parent._model
        self._role = parent._role
        self._binder = binder
        self._bound_cache: OrderedDict[tuple[Any, ...], ChatRunnable] = OrderedDict()
        self._bound_to_parent: dict[int, ChatRunnable] = {}

    def _concurrency_semaphore(self) -> asyncio.Semaphore | None:
        return self._parent._concurrency_semaphore()

    def _on_rate_limit(self, target: ChatRunnable) -> None:
        parent_target = self._bound_to_parent.get(id(target))
        if parent_target is not None:
            self._parent._on_rate_limit(parent_target)

    def _resolve_target(self) -> ChatRunnable:
        target_key, target = self._parent._active_target_with_key()
        cached = self._bound_cache.get(target_key)
        if cached is not None:
            self._bound_cache.move_to_end(target_key)
            return cached
        bound = self._binder(target)
        self._bound_cache[target_key] = bound
        self._bound_to_parent[id(bound)] = target
        if len(self._bound_cache) > _BOUND_CACHE_CAPACITY:
            _, evicted = self._bound_cache.popitem(last=False)
            self._bound_to_parent.pop(id(evicted), None)
        return bound

    def _record_metric(
        self,
        *,
        start: float,
        ok: bool,
        response: Any = None,
        in_tokens: int = 0,
        out_tokens: int = 0,
    ) -> None:
        self._parent._record_metric(
            start=start,
            ok=ok,
            response=response,
            in_tokens=in_tokens,
            out_tokens=out_tokens,
        )


def _resolve_model(config: LLMConfig, role: ModelRole, model: str | None) -> str:
    if model is not None and model.strip():
        return model.strip()
    if role == "router":
        return config.effective_router_model
    if role == "fast":
        return config.effective_fast_model
    if role == "agent":
        return config.effective_agent_model
    return config.model


def _resolve_temperature(config: LLMConfig, role: ModelRole, temperature: float | None) -> float:
    if temperature is not None:
        return temperature
    if role == "router":
        return 0.0
    return config.temperature


def _rotate_key_pool(
    pool: tuple[SecretStr, ...],
    start_index: int,
) -> tuple[SecretStr, tuple[SecretStr, ...]]:
    """Select the primary key at `start_index % len(pool)` and return remaining keys as backups."""
    if not pool:
        return SecretStr("not-set"), ()
    if len(pool) == 1:
        return pool[0], ()
    offset = start_index % len(pool)
    rotated = pool[offset:] + pool[:offset]
    return rotated[0], rotated[1:]


def _make_chat_openai(
    *,
    model: str,
    api_key: SecretStr,
    base_url: str | None,
    temperature: float,
    timeout: float,
    max_retries: int,
    max_completion_tokens: int | None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        default_headers=_DEFAULT_HEADERS,
        stream_usage=True,
    )


def _build_fallback_model(
    config: LLMConfig,
    *,
    default_model: str,
    temperature: float,
    timeout: float,
    max_completion_tokens: int | None,
) -> ChatOpenAI:
    return _make_chat_openai(
        model=config.fallback_model or default_model,
        api_key=config.fallback_api_key,
        base_url=config.fallback_base_url or config.base_url or None,
        temperature=temperature,
        timeout=timeout,
        max_retries=config.fallback_max_retries,
        max_completion_tokens=max_completion_tokens,
    )


def build_chat_model(
    config: LLMConfig,
    *,
    role: ModelRole = "default",
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    key_index: int | None = None,
    override: LLMOverride | None = None,
) -> ChatRunnable:
    """Build an OpenAI-compatible chat model with Key Pool rotation, BYOK override, and fallbacks."""
    active_temp = _resolve_temperature(config, role, temperature)
    active_timeout = config.timeout_seconds if timeout is None else timeout
    active_max_tokens: int | None = (
        (min(config.max_tokens, 400) if role == "router" else config.max_tokens)
        if config.max_tokens > 0
        else None
    )

    if override is not None and override.api_key.get_secret_value().strip():
        byok_model = _resolve_model(config, role, override.model or model)
        byok_base_url = override.base_url.strip() or config.base_url or None
        use_platform_fallback = config.has_fallback and not override.is_byok
        primary = _make_chat_openai(
            model=byok_model,
            api_key=override.api_key,
            base_url=byok_base_url,
            temperature=active_temp,
            timeout=active_timeout,
            max_retries=0 if use_platform_fallback else config.max_retries,
            max_completion_tokens=active_max_tokens,
        )
        if use_platform_fallback:
            return primary.with_fallbacks(
                [
                    _build_fallback_model(
                        config,
                        default_model=byok_model,
                        temperature=active_temp,
                        timeout=active_timeout,
                        max_completion_tokens=active_max_tokens,
                    )
                ]
            )
        return primary

    active_model = _resolve_model(config, role, model)
    active_base_url = config.effective_base_url(role) or None
    active_reasoning_effort = config.effective_reasoning_effort(role, active_model)
    rotation_idx = 0 if key_index is None else key_index
    primary_key, backup_keys = _rotate_key_pool(config.role_api_key_pool(role), rotation_idx)

    primary = _make_chat_openai(
        model=active_model,
        api_key=primary_key,
        base_url=active_base_url,
        temperature=active_temp,
        timeout=active_timeout,
        max_retries=config.max_retries,
        max_completion_tokens=active_max_tokens,
        reasoning_effort=active_reasoning_effort,
    )

    fallbacks: list[ChatRunnable] = [
        _make_chat_openai(
            model=active_model,
            api_key=extra_key,
            base_url=active_base_url,
            temperature=active_temp,
            timeout=active_timeout,
            max_retries=config.fallback_max_retries,
            max_completion_tokens=active_max_tokens,
            reasoning_effort=active_reasoning_effort,
        )
        for extra_key in backup_keys
    ]

    if config.has_fallback:
        fallbacks.append(
            _build_fallback_model(
                config,
                default_model=active_model,
                temperature=active_temp,
                timeout=active_timeout,
                max_completion_tokens=active_max_tokens,
            )
        )

    if fallbacks:
        return primary.with_fallbacks(fallbacks)

    return primary


__all__ = [
    "ChatRunnable",
    "ContextAwareChatRunnable",
    "LLMOverride",
    "ModelRole",
    "bind_llm_override",
    "build_chat_model",
    "get_llm_override",
    "is_safe_llm_base_url",
    "parse_llm_override",
]
