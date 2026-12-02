"""Bulkhead concurrency gate enforcing global and per-space active run limits."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_ACQUIRE_LUA = """
local gkey = KEYS[1]
local skey = KEYS[2]
local max_g = tonumber(ARGV[1])
local max_s = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local cur_g = tonumber(redis.call('GET', gkey) or '0')
if cur_g >= max_g then
  return {0, 1, cur_g}
end
local cur_s = tonumber(redis.call('GET', skey) or '0')
if cur_s >= max_s then
  return {0, 2, cur_s}
end
local new_g = redis.call('INCR', gkey)
redis.call('EXPIRE', gkey, ttl)
local new_s = redis.call('INCR', skey)
redis.call('EXPIRE', skey, ttl)
return {1, new_g, new_s}
"""

_RELEASE_LUA = """
local gkey = KEYS[1]
local skey = KEYS[2]
local cur_g = tonumber(redis.call('GET', gkey) or '0')
if cur_g > 0 then
  redis.call('DECR', gkey)
end
local cur_s = tonumber(redis.call('GET', skey) or '0')
if cur_s > 0 then
  redis.call('DECR', skey)
end
return 1
"""


class ConcurrencyGate(Protocol):
    """Port interface for global + per-space run concurrency admission control."""

    async def acquire(self, space_id: str) -> ConcurrencyPermit: ...

_BYTES_PER_GIB = 1024.0**3
_SLOTS_PER_CPU = 32
_SLOTS_PER_GIB = 32


def _detect_ram_gb() -> float | None:
    """Detect effective RAM in GiB (Linux cgroup v2 / /proc/meminfo or Windows)."""
    for path in (Path("/sys/fs/cgroup/memory.max"),):
        if path.is_file():
            try:
                raw = path.read_text(encoding="utf-8").strip()
                if raw and raw != "max" and int(raw) > 0:
                    return int(raw) / _BYTES_PER_GIB
            except (OSError, ValueError):
                # Fall through to host memory detection when cgroup limit is unreadable.
                pass

    proc_mem = Path("/proc/meminfo")
    if proc_mem.is_file():
        try:
            for line in proc_mem.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    if kb > 0:
                        return (kb * 1024.0) / _BYTES_PER_GIB
        except (OSError, ValueError, IndexError):
            # Fall through if /proc/meminfo format is unexpected.
            pass

    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        windll = getattr(ctypes, "windll", None)
        if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return float(stat.ullTotalPhys) / _BYTES_PER_GIB
    return None


def compute_concurrency_limits(
    *,
    cpu_count: int | None = None,
    ram_gb: float | None = None,
) -> tuple[int, int]:
    """Compute hardware-proportional `(max_global, max_per_space)` from effective CPU and RAM."""
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    mem = ram_gb if ram_gb is not None else _detect_ram_gb()
    cpu_cap = cpus * _SLOTS_PER_CPU
    if mem is not None and mem > 0:
        max_global = max(32, min(cpu_cap, int(mem * _SLOTS_PER_GIB)))
    else:
        max_global = max(32, cpu_cap)
    max_per_space = max(16, max_global // 4)
    return max_global, max_per_space


class ConcurrencyLimitError(RuntimeError):
    """Raised when global or per-space active run capacity is saturated."""

    def __init__(
        self,
        *,
        scope: Literal["global", "space"],
        limit: int,
        active: int,
        retry_after_seconds: int = 2,
    ) -> None:
        self.scope = scope
        self.limit = limit
        self.active = active
        self.retry_after_seconds = max(1, retry_after_seconds)
        super().__init__(f"Concurrency limit reached for {scope} ({active}/{limit}).")


class ConcurrencyPermit:
    """Idempotent async handle releasing an acquired concurrency slot exactly once."""

    def __init__(self, release_fn: Callable[[], Awaitable[None]]) -> None:
        self._release_fn = release_fn
        self._released = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._release_fn()

    async def __aenter__(self) -> ConcurrencyPermit:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        del exc_info
        await self.release()


class RunConcurrencyGate:
    """Atomic two-level bulkhead bounding simultaneous runs globally and per Flux space."""

    def __init__(
        self,
        *,
        max_global: int | None = None,
        max_per_space: int | None = None,
        retry_after_seconds: int = 2,
    ) -> None:
        auto_global, auto_space = compute_concurrency_limits()
        eff_global = auto_global if max_global is None else max_global
        eff_space = auto_space if max_per_space is None else max_per_space
        if eff_global < 1 or eff_space < 1:
            raise ValueError("max_global and max_per_space must be >= 1")
        self._max_global = eff_global
        self._max_per_space = min(eff_space, eff_global)
        self._retry_after_seconds = max(1, retry_after_seconds)
        self._lock = asyncio.Lock()
        self._active_global = 0
        self._active_by_space: dict[str, int] = {}

    @property
    def active_global(self) -> int:
        return self._active_global

    def active_for_space(self, space_id: str) -> int:
        return self._active_by_space.get(space_id, 0)

    async def acquire(self, space_id: str) -> ConcurrencyPermit:
        """Atomically reserve 1 global + 1 per-space slot, or raise `ConcurrencyLimitError`."""
        clean_space = space_id.strip() or "_default"
        async with self._lock:
            if self._active_global >= self._max_global:
                raise ConcurrencyLimitError(
                    scope="global",
                    limit=self._max_global,
                    active=self._active_global,
                    retry_after_seconds=self._retry_after_seconds,
                )
            space_active = self._active_by_space.get(clean_space, 0)
            if space_active >= self._max_per_space:
                raise ConcurrencyLimitError(
                    scope="space",
                    limit=self._max_per_space,
                    active=space_active,
                    retry_after_seconds=self._retry_after_seconds,
                )
            self._active_global += 1
            self._active_by_space[clean_space] = space_active + 1

        async def _release() -> None:
            async with self._lock:
                self._active_global = max(0, self._active_global - 1)
                remaining = self._active_by_space.get(clean_space, 0) - 1
                if remaining <= 0:
                    self._active_by_space.pop(clean_space, None)
                else:
                    self._active_by_space[clean_space] = remaining

        return ConcurrencyPermit(_release)


class RedisRunConcurrencyGate:
    """Cluster-wide atomic two-level bulkhead backed by Redis Lua scripts with local fallback."""

    def __init__(
        self,
        redis_client: Any,
        *,
        max_global: int | None = None,
        max_per_space: int | None = None,
        retry_after_seconds: int = 2,
        lease_ttl_seconds: int = 300,
        key_prefix: str = "ai:conc",
    ) -> None:
        auto_global, auto_space = compute_concurrency_limits()
        eff_global = auto_global if max_global is None else max_global
        eff_space = auto_space if max_per_space is None else max_per_space
        if eff_global < 1 or eff_space < 1:
            raise ValueError("max_global and max_per_space must be >= 1")
        self._redis = redis_client
        self._max_global = eff_global
        self._max_per_space = min(eff_space, eff_global)
        self._retry_after_seconds = max(1, retry_after_seconds)
        self._lease_ttl_seconds = max(30, lease_ttl_seconds)
        self._prefix = key_prefix.rstrip(":")
        self._fallback = RunConcurrencyGate(
            max_global=self._max_global,
            max_per_space=self._max_per_space,
            retry_after_seconds=self._retry_after_seconds,
        )

    async def acquire(self, space_id: str) -> ConcurrencyPermit:
        clean_space = space_id.strip() or "_default"
        gkey = f"{self._prefix}:global"
        skey = f"{self._prefix}:space:{clean_space}"
        try:
            res = await self._redis.eval(
                _ACQUIRE_LUA,
                2,
                gkey,
                skey,
                self._max_global,
                self._max_per_space,
                self._lease_ttl_seconds,
            )
        except (RedisError, OSError, TimeoutError, RuntimeError) as exc:
            logger.warning("Redis concurrency acquire failed (%s); falling back locally", exc)
            return await self._fallback.acquire(clean_space)

        allowed = int(res[0]) == 1
        if not allowed:
            scope: Literal["global", "space"] = "global" if int(res[1]) == 1 else "space"
            limit = self._max_global if scope == "global" else self._max_per_space
            raise ConcurrencyLimitError(
                scope=scope,
                limit=limit,
                active=int(res[2]),
                retry_after_seconds=self._retry_after_seconds,
            )

        async def _release() -> None:
            try:
                await self._redis.eval(_RELEASE_LUA, 2, gkey, skey)
            except (RedisError, OSError, TimeoutError, RuntimeError) as exc:
                logger.warning("Redis concurrency release failed (%s)", exc)

        return ConcurrencyPermit(_release)


def build_concurrency_gate(
    redis_client: Any | None = None,
    *,
    max_global: int | None = None,
    max_per_space: int | None = None,
    retry_after_seconds: int = 2,
) -> ConcurrencyGate:
    """Factory creating RedisRunConcurrencyGate when Redis is available, else local gate."""
    if redis_client is not None:
        return RedisRunConcurrencyGate(
            redis_client,
            max_global=max_global,
            max_per_space=max_per_space,
            retry_after_seconds=retry_after_seconds,
        )
    return RunConcurrencyGate(
        max_global=max_global,
        max_per_space=max_per_space,
        retry_after_seconds=retry_after_seconds,
    )
