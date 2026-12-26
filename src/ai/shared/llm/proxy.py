"""Metered Runnable proxy base for chat models with token telemetry and model-visible audit."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig

from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.errors import classify_upstream_failure, failure_metadata
from ai.shared.llm.output import extract_text
from ai.shared.resilience.audit_context import record_current_model_call
from ai.shared.resilience.deadline import remaining_seconds

ChatRunnable = Runnable[LanguageModelInput, AIMessage]


def _failure_text(exc: BaseException) -> str:
    metadata = failure_metadata(exc)
    if metadata["kind"] == "unknown":
        return f"{metadata['exception']}: {exc}"
    return f"{metadata['kind']}:{metadata['exception']}"


def _classify_upstream_error(exc: BaseException) -> tuple[bool, bool]:
    """Return `(is_rate_limit, is_failover_eligible)` for an LLM exception."""
    failure = classify_upstream_failure(exc)
    return failure.rate_limited, failure.retryable


def _extract_token_counts(message: Any) -> tuple[int, int]:
    """Extract `(input_tokens, output_tokens)` from LangChain `usage_metadata` or `token_usage`."""
    usage = RunUsage.from_message(message)
    if usage.input_tokens or usage.output_tokens:
        return usage.input_tokens, usage.output_tokens
    meta = getattr(message, "response_metadata", None)
    if isinstance(meta, dict):
        token_usage = meta.get("token_usage")
        if isinstance(token_usage, dict):
            return (
                max(0, int(token_usage.get("prompt_tokens") or 0)),
                max(0, int(token_usage.get("completion_tokens") or 0)),
            )
    return 0, 0


class _MeteredProxyRunnable(Runnable[LanguageModelInput, AIMessage]):
    """Shared metered `invoke`/`ainvoke`/`stream`/`astream` proxy for context-aware chat models."""

    def _resolve_target(self) -> ChatRunnable:
        raise NotImplementedError

    def _record_metric(
        self,
        *,
        start: float,
        ok: bool,
        response: Any = None,
        in_tokens: int = 0,
        out_tokens: int = 0,
    ) -> None:
        raise NotImplementedError

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        start = time.perf_counter()
        response: AIMessage | None = None
        ok = False
        try:
            target = self._resolve_target()
            try:
                response = target.invoke(input, config=config, **kwargs)
            except Exception as exc:
                is_429, can_failover = _classify_upstream_error(exc)
                if not can_failover:
                    raise
                self._on_upstream_error(target, is_rate_limit=is_429)
                alt = self._fallback_on_upstream_error(target, exc)
                if alt is None or alt is target:
                    raise
                response = alt.invoke(input, config=config, **kwargs)
            ok = True
            return response
        finally:
            in_tok, out_tok = _extract_token_counts(response) if response is not None else (0, 0)
            self._record_metric(
                start=start,
                ok=ok,
                response=response,
                in_tokens=in_tok,
                out_tokens=out_tok,
            )

    async def _record_audit(
        self,
        *,
        raw_input: Any,
        start: float,
        ok: bool,
        output_text: str,
        in_tokens: int,
        out_tokens: int,
        error: str | None = None,
    ) -> None:
        await record_current_model_call(
            raw_input=raw_input,
            model=str(getattr(self, "_model", "") or ""),
            role=str(getattr(self, "_role", "") or ""),
            output_text=output_text,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            ok=ok,
            error=error,
        )

    def _concurrency_semaphore(self) -> asyncio.Semaphore | None:
        return None

    def _request_timeout_seconds(self) -> float | None:
        """Return the hard per-call timeout enforced at the gateway seam."""
        return None

    def _on_rate_limit(self, target: ChatRunnable) -> None:
        del target

    def _on_upstream_error(self, target: ChatRunnable, *, is_rate_limit: bool) -> None:
        if is_rate_limit:
            self._on_rate_limit(target)

    def _fallback_on_upstream_error(
        self,
        target: ChatRunnable,
        exc: BaseException,
    ) -> ChatRunnable | None:
        del target, exc
        return None

    async def _ainvoke_with_sem(
        self,
        target: ChatRunnable,
        input: LanguageModelInput,
        config: RunnableConfig | None,
        kwargs: dict[str, Any],
    ) -> AIMessage:
        sem = self._concurrency_semaphore()
        configured_timeout = self._request_timeout_seconds()
        remaining = remaining_seconds(config)
        timeout_seconds = configured_timeout
        if remaining is not None:
            timeout_seconds = (
                remaining if timeout_seconds is None else min(timeout_seconds, remaining)
            )
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise TimeoutError("request deadline exhausted before provider call")

        async def _invoke() -> AIMessage:
            if sem is not None:
                async with sem:
                    return await target.ainvoke(input, config=config, **kwargs)
            return await target.ainvoke(input, config=config, **kwargs)

        if timeout_seconds is not None:
            return await asyncio.wait_for(_invoke(), timeout=timeout_seconds)
        if sem is not None:
            async with sem:
                return await target.ainvoke(input, config=config, **kwargs)
        return await target.ainvoke(input, config=config, **kwargs)

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        start = time.perf_counter()
        response: AIMessage | None = None
        err_msg: str | None = None
        ok = False
        closing = False
        target = self._resolve_target()
        try:
            response = await self._ainvoke_with_sem(target, input, config, kwargs)
            ok = True
            return response
        except (GeneratorExit, asyncio.CancelledError):
            closing = True
            raise
        except Exception as exc:
            is_429, can_failover = _classify_upstream_error(exc)
            if can_failover:
                self._on_upstream_error(target, is_rate_limit=is_429)
            alt = self._fallback_on_upstream_error(target, exc) if can_failover else None
            if alt is not None and alt is not target:
                try:
                    response = await self._ainvoke_with_sem(alt, input, config, kwargs)
                    ok = True
                    return response
                except (GeneratorExit, asyncio.CancelledError):
                    closing = True
                    raise
                except Exception as fb_exc:
                    fb_429, fb_fail = _classify_upstream_error(fb_exc)
                    if fb_fail:
                        self._on_upstream_error(alt, is_rate_limit=fb_429)
                    err_msg = _failure_text(fb_exc)
                    raise
            err_msg = _failure_text(exc)
            raise
        finally:
            in_tok, out_tok = _extract_token_counts(response) if response is not None else (0, 0)
            self._record_metric(
                start=start, ok=ok, response=response, in_tokens=in_tok, out_tokens=out_tok
            )
            if not closing:
                await self._record_audit(
                    raw_input=input,
                    start=start,
                    ok=ok,
                    output_text=extract_text(response.content) if response is not None else "",
                    in_tokens=in_tok,
                    out_tokens=out_tok,
                    error=err_msg,
                )

    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[AIMessage]:
        start = time.perf_counter()
        in_tok = 0
        out_tok = 0
        last_chunk: Any = None
        ok = False
        attempted_targets: set[int] = set()
        target: ChatRunnable | None = None
        stream_started = False
        try:
            while True:
                target = self._resolve_target() if not attempted_targets else target
                if target is None or id(target) in attempted_targets:
                    raise RuntimeError("no unused LLM target remains")
                attempted_targets.add(id(target))
                try:
                    for chunk in target.stream(input, config=config, **kwargs):
                        last_chunk = chunk
                        stream_started = True
                        c_in, c_out = _extract_token_counts(chunk)
                        in_tok += c_in
                        out_tok += c_out
                        yield chunk
                    ok = True
                    break
                except Exception as exc:
                    is_429, can_failover = _classify_upstream_error(exc)
                    if can_failover:
                        self._on_upstream_error(target, is_rate_limit=is_429)
                    alt = (
                        self._fallback_on_upstream_error(target, exc)
                        if can_failover and not stream_started
                        else None
                    )
                    if alt is None or id(alt) in attempted_targets:
                        raise
                    target = alt
        finally:
            self._record_metric(
                start=start,
                ok=ok,
                response=last_chunk,
                in_tokens=in_tok,
                out_tokens=out_tok,
            )

    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        start = time.perf_counter()
        in_tok = 0
        out_tok = 0
        last_chunk: Any = None
        text_parts: list[str] = []
        err_msg: str | None = None
        ok = False
        closing = False
        sem = self._concurrency_semaphore()
        target: ChatRunnable | None = None
        attempted_targets: set[int] = set()
        stream_started = False
        try:
            while True:
                target = self._resolve_target() if not attempted_targets else target
                if target is None or id(target) in attempted_targets:
                    raise RuntimeError("no unused LLM target remains")
                attempted_targets.add(id(target))
                try:
                    async with AsyncExitStack() as stack:
                        if sem is not None:
                            await stack.enter_async_context(sem)
                        timeout_seconds = self._request_timeout_seconds()
                        remaining = remaining_seconds(config)
                        if remaining is not None:
                            timeout_seconds = (
                                remaining
                                if timeout_seconds is None
                                else min(timeout_seconds, remaining)
                            )
                        if timeout_seconds is not None and timeout_seconds <= 0:
                            raise TimeoutError("request deadline exhausted before stream")

                        target_ref = target

                        async def _iterate(
                            stream_target: ChatRunnable = target_ref,
                        ) -> AsyncIterator[AIMessage]:
                            async for item in stream_target.astream(input, config=config, **kwargs):
                                yield item

                        iterator = _iterate()
                        if timeout_seconds is None:
                            async for chunk in iterator:
                                last_chunk = chunk
                                stream_started = True
                                c_in, c_out = _extract_token_counts(chunk)
                                in_tok += c_in
                                out_tok += c_out
                                part = extract_text(getattr(chunk, "content", ""))
                                if part:
                                    text_parts.append(part)
                                yield chunk
                        else:
                            async with asyncio.timeout(timeout_seconds):
                                async for chunk in iterator:
                                    last_chunk = chunk
                                    stream_started = True
                                    c_in, c_out = _extract_token_counts(chunk)
                                    in_tok += c_in
                                    out_tok += c_out
                                    part = extract_text(getattr(chunk, "content", ""))
                                    if part:
                                        text_parts.append(part)
                                    yield chunk
                    ok = True
                    break
                except (GeneratorExit, asyncio.CancelledError):
                    raise
                except Exception as exc:
                    is_429, can_failover = _classify_upstream_error(exc)
                    if can_failover:
                        self._on_upstream_error(target, is_rate_limit=is_429)
                    alt = (
                        self._fallback_on_upstream_error(target, exc)
                        if can_failover and not stream_started
                        else None
                    )
                    if alt is None or id(alt) in attempted_targets:
                        err_msg = _failure_text(exc)
                        raise
                    target = alt
        except (GeneratorExit, asyncio.CancelledError):
            closing = True
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if target is not None and (
                status_code == 429 or "ratelimit" in type(exc).__name__.lower()
            ):
                self._on_rate_limit(target)
            err_msg = _failure_text(exc)
            raise
        finally:
            self._record_metric(
                start=start,
                ok=ok,
                response=last_chunk,
                in_tokens=in_tok,
                out_tokens=out_tok,
            )
            if not closing:
                await self._record_audit(
                    raw_input=input,
                    start=start,
                    ok=ok,
                    output_text="".join(text_parts),
                    in_tokens=in_tok,
                    out_tokens=out_tok,
                    error=err_msg,
                )
