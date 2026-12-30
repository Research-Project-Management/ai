"""Bulkhead concurrency gate enforcing global and per-space active run limits."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, Literal, Protocol, Self

from redis.exceptions import RedisError

from ai.shared.resilience.contracts import await_redis

logger = logging.getLogger(__name__)


async def bounded_gather(
    items: Iterable[Any],
    worker: Callable[[Any], Awaitable[Any]],
    *,
    limit: int,
    return_exceptions: bool = False,
) -> list[Any]:
    """Run an input-sized fan-out with an explicit concurrency ceiling."""
    if limit < 1:
        raise ValueError("bounded_gather limit must be >= 1")
    values = list(items)
    if not values:
        return []
    semaphore = asyncio.Semaphore(limit)

    async def _run(value: Any) -> Any:
        async with semaphore:
            return await worker(value)

    return list(
        await asyncio.gather(
            *(_run(value) for value in values),
            return_exceptions=return_exceptions,
        )
    )

_ACQUIRE_LUA = """
local gkey = KEYS[1]
local skey = KEYS[2]
local max_g = tonumber(ARGV[1])
local max_s = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local member = ARGV[4]
local t = redis.call('TIME')
local now = tonumber(t[1]) + (tonumber(t[2]) / 1000000.0)
local expires_at = now + ttl
redis.call('ZREMRANGEBYSCORE', gkey, '-inf', now)
redis.call('ZREMRANGEBYSCORE', skey, '-inf', now)
local cur_g = tonumber(redis.call('ZCARD', gkey))
if cur_g >= max_g then
  return {0, 1, cur_g}
end
local cur_s = tonumber(redis.call('ZCARD', skey))
if cur_s >= max_s then
  return {0, 2, cur_s}
end
redis.call('ZADD', gkey, expires_at, member)
redis.call('EXPIRE', gkey, ttl + 60)
redis.call('ZADD', skey, expires_at, member)
redis.call('EXPIRE', skey, ttl + 60)
return {1, cur_g + 1, cur_s + 1}
"""

_RELEASE_LUA = """
local gkey = KEYS[1]
local skey = KEYS[2]
local member = ARGV[1]
redis.call('ZREM', gkey, member)
redis.call('ZREM', skey, member)
return 1
"""

_RENEW_LUA = """
local gkey = KEYS[1]
local skey = KEYS[2]
local member = ARGV[1]
local expires_at = tonumber(ARGV[2])
if redis.call('ZSCORE', gkey, member) == false or redis.call('ZSCORE', skey, member) == false then
  return 0
end
redis.call('ZADD', gkey, expires_at, member)
redis.call('ZADD', skey, expires_at, member)
return 1
"""


class ConcurrencyGate(Protocol):
    """Port interface for global + per-space run concurrency admission control."""

    async def acquire(self, space_id: str) -> ConcurrencyPermit: ...


_BYTES_PER_GIB = 1024.0**3
_SLOTS_PER_CPU = 32
_SLOTS_PER_GIB = 32
_DEFAULT_MEM_MAX_PATH = Path("/sys/fs/cgroup/memory.max")
_DEFAULT_CGROUP_V1_MEM_LIMIT_PATH = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
_DEFAULT_CGROUP_V1_MEM_NO_LIMIT = 1 << 60
_DEFAULT_PROC_MEMINFO_PATH = Path("/proc/meminfo")


def _read_cgroup_memory_gb(mem_max_path: Path) -> float | None:
    if not mem_max_path.is_file():
        return None
    try:
        raw = mem_max_path.read_text(encoding="utf-8").strip()
    except OSError:
        # Unreadable cgroup file; fall through to host memory detection.
        return None
    if not raw or raw == "max":
        return None
    try:
        limit_bytes = int(raw)
    except ValueError:
        # Unexpected cgroup limit format; ignore cgroup quota.
        return None
    if limit_bytes <= 0 or limit_bytes >= _DEFAULT_CGROUP_V1_MEM_NO_LIMIT:
        return None
    return limit_bytes / _BYTES_PER_GIB


def _read_cgroup_v1_memory_gb() -> float | None:
    """Read the Docker cgroup v1 memory ceiling when v2 is unavailable."""
    return _read_cgroup_memory_gb(_DEFAULT_CGROUP_V1_MEM_LIMIT_PATH)


def _read_proc_meminfo_gb(proc_meminfo_path: Path) -> float | None:
    if not proc_meminfo_path.is_file():
        return None
    try:
        lines = proc_meminfo_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        # Unreadable /proc/meminfo; fall through to OS fallback.
        return None
    for line in lines:
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    kb = int(parts[1])
                except ValueError:
                    # Malformed MemTotal value; return None cleanly.
                    return None
                if kb > 0:
                    return (kb * 1024.0) / _BYTES_PER_GIB
    return None


def detect_ram_gb(
    mem_max_path: Path = _DEFAULT_MEM_MAX_PATH,
    proc_meminfo_path: Path = _DEFAULT_PROC_MEMINFO_PATH,
    *,
    allow_windows_fallback: bool | None = None,
) -> float | None:
    """Detect effective RAM ceiling in GiB from cgroup v2, `/proc/meminfo`, or Windows API."""
    cgroup_gb = _read_cgroup_memory_gb(mem_max_path)
    if cgroup_gb is None and mem_max_path == _DEFAULT_MEM_MAX_PATH:
        cgroup_gb = _read_cgroup_v1_memory_gb()
    host_gb = _read_proc_meminfo_gb(proc_meminfo_path)
    if cgroup_gb is not None and host_gb is not None:
        return min(cgroup_gb, host_gb)
    if cgroup_gb is not None or host_gb is not None:
        return cgroup_gb if cgroup_gb is not None else host_gb

    use_win = (
        allow_windows_fallback
        if allow_windows_fallback is not None
        else (
            mem_max_path == _DEFAULT_MEM_MAX_PATH
            and proc_meminfo_path == _DEFAULT_PROC_MEMINFO_PATH
        )
    )
    if use_win and sys.platform == "win32":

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
    mem = ram_gb if ram_gb is not None else detect_ram_gb()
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


class ConcurrencyBackendUnavailableError(RuntimeError):
    """Raised when distributed concurrency cannot be checked safely."""


class ConcurrencyPermit:
    """Idempotent async handle releasing an acquired concurrency slot exactly once."""

    def __init__(
        self,
        release_fn: Callable[[], Awaitable[None]],
        *,
        renew_fn: Callable[[], Awaitable[bool]] | None = None,
        renew_interval_seconds: float | None = None,
    ) -> None:
        self._release_fn = release_fn
        self._released = False
        self._heartbeat: asyncio.Task[None] | None = None
        if renew_fn is not None and renew_interval_seconds is not None:
            self._heartbeat = asyncio.create_task(
                self._run_heartbeat(renew_fn, renew_interval_seconds)
            )

    async def _run_heartbeat(
        self, renew_fn: Callable[[], Awaitable[bool]], interval: float
    ) -> None:
        try:
            while not self._released:
                await asyncio.sleep(interval)
                if not await renew_fn():
                    return
        except asyncio.CancelledError:
            raise
        except (RedisError, OSError, TimeoutError, RuntimeError) as exc:
            logger.warning("Concurrency lease heartbeat failed: %s", type(exc).__name__)

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            try:
                await self._heartbeat
            except asyncio.CancelledError:
                # Cancellation is the normal shutdown path for the lease heartbeat.
                pass
            self._heartbeat = None
        await self._release_fn()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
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
        if max_global is None or max_per_space is None:
            auto_global, auto_space = compute_concurrency_limits()
        else:
            auto_global, auto_space = max_global, max_per_space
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

    async def acquire(self, space_id: str) -> ConcurrencyPermit:
        """Atomically reserve 1 global + 1 per-space slot, or raise `ConcurrencyLimitError`."""
        clean_space = space_id.strip()
        if not clean_space:
            raise ValueError("Concurrency gate requires a canonical space_id")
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
        if max_global is None or max_per_space is None:
            auto_global, auto_space = compute_concurrency_limits()
        else:
            auto_global, auto_space = max_global, max_per_space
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
        clean_space = space_id.strip()
        if not clean_space:
            raise ValueError("Concurrency gate requires a canonical space_id")
        gkey = f"{self._prefix}:z:global"
        skey = f"{self._prefix}:z:space:{clean_space}"
        member = uuid.uuid4().hex
        try:
            res = await await_redis(
                self._redis.eval(
                    _ACQUIRE_LUA,
                    2,
                    gkey,
                    skey,
                    self._max_global,
                    self._max_per_space,
                    self._lease_ttl_seconds,
                    member,
                )
            )
        except (RedisError, OSError, TimeoutError, RuntimeError) as exc:
            logger.error("Redis concurrency acquire failed; refusing unsafe local fallback: %s", exc)
            raise ConcurrencyBackendUnavailableError(
                "Distributed concurrency control is temporarily unavailable."
            ) from exc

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
                await await_redis(self._redis.eval(_RELEASE_LUA, 2, gkey, skey, member))
            except (RedisError, OSError, TimeoutError, RuntimeError) as exc:
                logger.warning("Redis concurrency release failed (%s)", exc)

        async def _renew() -> bool:
            now = await await_redis(self._redis.time())
            now_seconds = float(now[0]) + float(now[1]) / 1_000_000.0
            result = await await_redis(
                self._redis.eval(
                    _RENEW_LUA,
                    2,
                    gkey,
                    skey,
                    member,
                    now_seconds + self._lease_ttl_seconds,
                )
            )
            return int(result) == 1

        return ConcurrencyPermit(
            _release,
            renew_fn=_renew,
            renew_interval_seconds=max(1.0, self._lease_ttl_seconds / 3.0),
        )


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
