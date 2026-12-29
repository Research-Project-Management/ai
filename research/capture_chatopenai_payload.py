"""Capture the exact ChatOpenAI request body without contacting a provider."""

from __future__ import annotations

import asyncio
import json

import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr


async def main() -> None:
    captured: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in {"authorization", "x-api-key"}
        }
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "mock-response",
                "object": "chat.completion",
                "created": 0,
                "model": "mock-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        model = ChatOpenAI(
            model="gemini-3.1-flash-lite-preview",
            api_key=SecretStr("redacted"),
            base_url="https://api.tozpie.net/v1",
            timeout=120,
            max_retries=0,
            temperature=0,
            stream_usage=True,
            http_async_client=client,
        )
        await model.ainvoke([HumanMessage(content="Reply only OK")])
    finally:
        await client.aclose()

    print(json.dumps(captured, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
