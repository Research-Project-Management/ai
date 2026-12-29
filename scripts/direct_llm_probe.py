"""Minimal provider connector probe; intentionally bypasses the AI application graph."""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

import httpx
import openai
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from ai.shared.config.settings import Settings


async def main() -> None:
    settings = Settings()
    config = settings.llm
    print(
        {
            "host": urlparse(config.base_url).hostname,
            "model": config.model,
            "key_present": bool(config.default_api_key.get_secret_value()),
        }
    )
    client = ChatOpenAI(
        model=config.model,
        api_key=config.default_api_key,
        base_url=config.base_url,
        timeout=max(config.attempt_timeout_seconds, 30.0),
        max_retries=0,
        stream_usage=True,
    )
    try:
        response = await client.ainvoke([HumanMessage(content="Xin chào. Trả lời một câu ngắn.")])
    except (openai.APIError, httpx.HTTPError, OSError, TimeoutError) as exc:
        causes: list[str] = []
        cause = exc.__cause__ or exc.__context__
        for _ in range(4):
            if cause is None:
                break
            causes.append(f"{type(cause).__name__}: {str(cause)[:160]}")
            cause = cause.__cause__ or cause.__context__
        print({"ok": False, "type": type(exc).__name__, "message": str(exc)[:500], "causes": causes})
        return
    print(
        {
            "ok": True,
            "content": str(response.content)[:500],
            "usage": getattr(response, "usage_metadata", {}),
        }
    )


if __name__ == "__main__":
    asyncio.run(main())
