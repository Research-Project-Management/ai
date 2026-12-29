"""Probe each configured LLM role independently without gateway or agent logic."""

from __future__ import annotations

import asyncio
import socket
from urllib.parse import urlparse

import httpx
import openai
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from ai.shared.config.settings import Settings


async def probe(role: str, model: str, key: SecretStr, base_url: str) -> None:
    secret = key.get_secret_value()
    print({"role": role, "host": urlparse(base_url).hostname, "model": model, "key_present": bool(secret)})
    client = ChatOpenAI(model=model, api_key=key, base_url=base_url, timeout=15, max_retries=0)
    try:
        response = await client.ainvoke([HumanMessage(content="Trả lời đúng một từ: OK")])
    except (openai.APIError, httpx.HTTPError, OSError, TimeoutError) as exc:
        cause = exc.__cause__ or exc.__context__
        print({"role": role, "ok": False, "error": type(exc).__name__, "cause": type(cause).__name__ if cause else None})
        return
    print({"role": role, "ok": True, "content": str(response.content)[:100]})


async def main() -> None:
    config = Settings().llm
    host = urlparse(config.base_url).hostname
    try:
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        print({"dns_ok": False, "host": host, "error": type(exc).__name__, "message": str(exc)[:160]})
    else:
        print({"dns_ok": True, "host": host})
    await probe("default", config.effective_default_model, config.default_api_key, config.base_url)
    await probe(
        "orchestrator",
        config.effective_orchestrator_model,
        config.orchestrator_api_key,
        config.base_url,
    )
    await probe(
        "execution",
        config.effective_execution_model,
        config.execution_api_key,
        config.base_url,
    )


if __name__ == "__main__":
    asyncio.run(main())
