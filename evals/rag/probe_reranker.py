"""Probe the configured reranker endpoint without exposing credentials."""

from __future__ import annotations

import asyncio

import httpx

from ai.agents.rag.capabilities.retrieval.reranker import resolve_remote_rerank_target
from ai.shared.config.settings import load_settings


async def main() -> None:
    settings = load_settings()
    target = resolve_remote_rerank_target(
        settings.rerank,
        embedding_base_url=settings.embedding.base_url,
        embedding_api_key=settings.embedding.api_key.get_secret_value(),
    )
    if target is None:
        print({"configured": False})
        return
    base_url, api_key, model = target
    payload = {
        "model": model,
        "query": "what is the method?",
        "documents": ["This paper describes a method.", "Unrelated text."],
        "top_n": 2,
    }
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post(
            f"{base_url.rstrip('/')}/rerank",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
    print(
        {
            "configured": True,
            "endpoint": f"{base_url.rstrip('/')}/rerank",
            "model": model,
            "status": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "body_prefix": response.text[:300],
        }
    )


if __name__ == "__main__":
    asyncio.run(main())
