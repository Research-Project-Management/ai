"""Context-aware LLM pool router with Round-Robin key rotation, cooldowns, and BYOK caching."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableWithFallbacks
from pydantic import SecretStr

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.catalog import estimate_model_cost
from ai.shared.llm.factory import (
    ModelRole,
    build_chat_model,
    build_primary_platform_fallback,
    resolve_role_model,
    with_provider_fallbacks,
)
from ai.shared.llm.override import LLMOverride, get_llm_override
from ai.shared.llm.proxy import ChatRunnable, _MeteredProxyRunnable
from ai.shared.resilience.metrics import LLMCallMetrics

_BYOK_CLIENT_CACHE_CAPACITY = 64
_CATALOG_POOL_CACHE_CAPACITY = 16
_BOUND_CACHE_CAPACITY = 64
_CATALOG_OVERRIDE_ROLES: frozenset[ModelRole] = frozenset({"default", "execution"})
_DEFAULT_UNHEALTHY_TTL_SECONDS = 120.0
_UNHEALTHY_MODELS: dict[str, float] = {}


def mark_model_unhealthy(
    model_id: str,
    *,
    ttl_seconds: float = _DEFAULT_UNHEALTHY_TTL_SECONDS,
) -> None:
    """Temporarily mark a model unhealthy so catalogs hide it and orchestrator falls back."""
    normalized = model_id.strip().lower()
    if not normalized or normalized == "auto":
        return
    _UNHEALTHY_MODELS[normalized] = time.monotonic() + max(1.0, ttl_seconds)


def is_model_unhealthy(model_id: str) -> bool:
    """Return True if ``model_id`` is currently within its unhealthy cooldown window."""
    normalized = model_id.strip().lower()
    if not normalized or normalized == "auto":
        return False
    deadline = _UNHEALTHY_MODELS.get(normalized)
    if deadline is None:
        return False
    if deadline <= time.monotonic():
        _UNHEALTHY_MODELS.pop(normalized, None)
        return False
    return True


def clear_unhealthy_models() -> None:
    """Reset the unhealthy model cooldown registry."""
    _UNHEALTHY_MODELS.clear()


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
        self._catalog_pools: OrderedDict[str, tuple[ChatRunnable, ...]] = OrderedDict()
        self._close_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._rr_counter = itertools.count()
        self._sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(config.max_concurrent_requests)
            if config.max_concurrent_requests > 0
            else None
        )
        self._cooldown_until: dict[int, float] = {}
        self._cross_role_cooldown_until: float = 0.0
        self._cross_role_fallback: ChatRunnable | None = (
            build_primary_platform_fallback(
                config,
                role=role,
                temperature=temperature,
                timeout=timeout,
            )
            if platform_pool is None and model is None
            else None
        )
        self._platform_pool: tuple[ChatRunnable, ...] = self._build_rotated_pool(
            platform_runnable,
            explicit_pool=platform_pool,
            model_override=self._model,
        )

    def _concurrency_semaphore(self) -> asyncio.Semaphore | None:
        return self._sem

    def _request_timeout_seconds(self) -> float | None:
        """Enforce the configured provider timeout around every routed invocation."""
        return max(0.1, self._timeout or self._config.timeout_seconds)

    def _on_rate_limit(self, target: ChatRunnable, *, cooldown_seconds: float = 60.0) -> None:
        deadline = time.monotonic() + cooldown_seconds
        if self._cross_role_fallback is not None and target is self._cross_role_fallback:
            self._cross_role_cooldown_until = deadline
            return
        for idx, candidate in enumerate(self._platform_pool):
            if candidate is target:
                self._cooldown_until[idx] = deadline
                return
        for pool in self._catalog_pools.values():
            for idx, candidate in enumerate(pool):
                if candidate is target:
                    self._cooldown_until[idx] = deadline
                    return

    def _on_upstream_error(self, target: ChatRunnable, *, is_rate_limit: bool) -> None:
        self._on_rate_limit(target, cooldown_seconds=60.0 if is_rate_limit else 30.0)
        if not is_rate_limit:
            override = self._active_override()
            model_name = (
                override.model.strip()
                if override is not None and override.model.strip()
                else resolve_role_model(self._config, self._role, self._model)
            )
            if model_name:
                mark_model_unhealthy(model_name)

    def _fallback_on_upstream_error(
        self,
        target: ChatRunnable,
        exc: BaseException,
    ) -> ChatRunnable | None:
        del exc
        if self._active_override() is not None or self._cross_role_fallback is None:
            return None
        now = time.monotonic()
        if target is self._cross_role_fallback:
            return self._platform_pool[0] if self._platform_pool else None
        if self._cross_role_cooldown_until <= now:
            return self._cross_role_fallback
        return None

    def _build_rotated_pool(
        self,
        platform_runnable: ChatRunnable,
        *,
        explicit_pool: Sequence[ChatRunnable] | None,
        model_override: str | None,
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
                    with_provider_fallbacks(rot_primary, rot_fallbacks)
                    if rot_fallbacks
                    else rot_primary
                )
            return tuple(pool)

        pool = [platform_runnable]
        for offset in range(1, n_keys):
            key_idx = (start_idx + offset) % n_keys
            pool.append(
                build_chat_model(
                    self._config,
                    role=self._role,
                    model=model_override,
                    temperature=self._temperature,
                    timeout=self._timeout,
                    key_index=key_idx,
                )
            )
        return tuple(pool)

    def _get_or_create_catalog_pool(self, catalog_model: str) -> tuple[ChatRunnable, ...]:
        cached = self._catalog_pools.get(catalog_model)
        if cached is not None:
            self._catalog_pools.move_to_end(catalog_model)
            return cached
        primary_runnable = build_chat_model(
            self._config,
            role=self._role,
            model=catalog_model,
            temperature=self._temperature,
            timeout=self._timeout,
            key_index=0,
        )
        pool = self._build_rotated_pool(
            primary_runnable,
            explicit_pool=None,
            model_override=catalog_model,
        )
        self._catalog_pools[catalog_model] = pool
        while len(self._catalog_pools) > _CATALOG_POOL_CACHE_CAPACITY:
            _, evicted_pool = self._catalog_pools.popitem(last=False)
            for runnable in evicted_pool:
                _schedule_close_chat_runnable(runnable, task_registry=self._close_tasks)
        return pool

    def _select_from_pool(
        self,
        pool: tuple[ChatRunnable, ...],
        *,
        pool_tag: str,
    ) -> tuple[tuple[Any, ...], ChatRunnable]:
        now = time.monotonic()
        cross_fb = (
            self._cross_role_fallback
            if (
                pool_tag == "pool"
                and self._cross_role_fallback is not None
                and self._cross_role_cooldown_until <= now
                and self._active_override() is None
            )
            else None
        )
        if len(pool) == 1:
            if cross_fb is not None and self._cooldown_until.get(0, 0.0) > now:
                return (f"{pool_tag}:default_fallback", 0), cross_fb
            return (pool_tag, 0), pool[0]
        pool_size = len(pool)
        start_idx = next(self._rr_counter) % pool_size
        for offset in range(pool_size):
            idx = (start_idx + offset) % pool_size
            if self._cooldown_until.get(idx, 0.0) <= now:
                return (pool_tag, idx), pool[idx]
        if cross_fb is not None:
            return (f"{pool_tag}:default_fallback", 0), cross_fb
        best_idx = min(range(pool_size), key=lambda i: self._cooldown_until.get(i, 0.0))
        return (pool_tag, best_idx), pool[best_idx]

    @property
    def runnable(self) -> Any:
        return getattr(self._platform, "runnable", self._platform)

    @property
    def fallbacks(self) -> list[Any]:
        return list(getattr(self._platform, "fallbacks", ()))

    def _active_override(self) -> LLMOverride | None:
        override = get_llm_override()
        if self._role == "orchestrator":
            default_role_model = resolve_role_model(self._config, self._role, self._model)
            if not is_model_unhealthy(default_role_model):
                return None
            if override is None or is_model_unhealthy(override.model):
                return None
            return override
        if override is None:
            return None
        if not override.is_byok and self._role not in _CATALOG_OVERRIDE_ROLES:
            return None
        return override

    def _active_target_with_key(self) -> tuple[tuple[Any, ...], ChatRunnable]:
        override = self._active_override()
        if override is not None:
            if override.is_byok:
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
            else:
                catalog_model = override.model.strip()
                default_role_model = resolve_role_model(self._config, self._role, self._model)
                if catalog_model and catalog_model != default_role_model:
                    catalog_pool = self._get_or_create_catalog_pool(catalog_model)
                    return self._select_from_pool(
                        catalog_pool,
                        pool_tag=f"catalog:{catalog_model}",
                    )
        return self._select_from_pool(self._platform_pool, pool_tag="pool")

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
        return resolve_role_model(self._config, self._role, override_model or self._model)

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
            estimated_cost_usd=estimate_model_cost(
                model_name,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
            ),
        )

    def _resolve_target(self) -> ChatRunnable:
        return self._active_target()

    async def aclose(self) -> None:
        """Close cached BYOK/catalog clients, platform pool clients, and drain close tasks."""
        if not self._closed:
            self._closed = True
            while self._byok_cache:
                _, evicted = self._byok_cache.popitem(last=False)
                _schedule_close_chat_runnable(evicted, task_registry=self._close_tasks)
            while self._catalog_pools:
                _, evicted_pool = self._catalog_pools.popitem(last=False)
                for runnable in evicted_pool:
                    _schedule_close_chat_runnable(runnable, task_registry=self._close_tasks)
            for runnable in self._platform_pool:
                _schedule_close_chat_runnable(runnable, task_registry=self._close_tasks)
            if self._cross_role_fallback is not None:
                _schedule_close_chat_runnable(
                    self._cross_role_fallback, task_registry=self._close_tasks
                )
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
        return bound_primary.with_fallbacks(
            bound_fallbacks,
            exceptions_to_handle=target.exceptions_to_handle,
        )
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

    def _request_timeout_seconds(self) -> float | None:
        return self._parent._request_timeout_seconds()

    def _on_rate_limit(self, target: ChatRunnable) -> None:
        parent_target = self._bound_to_parent.get(id(target))
        if parent_target is not None:
            self._parent._on_rate_limit(parent_target)

    def _on_upstream_error(self, target: ChatRunnable, *, is_rate_limit: bool) -> None:
        parent_target = self._bound_to_parent.get(id(target))
        if parent_target is not None:
            self._parent._on_upstream_error(parent_target, is_rate_limit=is_rate_limit)

    def _fallback_on_upstream_error(
        self,
        target: ChatRunnable,
        exc: BaseException,
    ) -> ChatRunnable | None:
        parent_target = self._bound_to_parent.get(id(target))
        if parent_target is None:
            return None
        alt_parent = self._parent._fallback_on_upstream_error(parent_target, exc)
        if alt_parent is None:
            return None
        alt_key = ("pool:default_fallback", 0)
        cached = self._bound_cache.get(alt_key)
        if cached is not None:
            return cached
        bound = self._binder(alt_parent)
        self._bound_cache[alt_key] = bound
        self._bound_to_parent[id(bound)] = alt_parent
        return bound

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


__all__ = [
    "ContextAwareChatRunnable",
    "_schedule_close_chat_runnable",
    "clear_unhealthy_models",
    "is_model_unhealthy",
    "mark_model_unhealthy",
]
