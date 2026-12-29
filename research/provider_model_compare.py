"""Hold transport and payload constant while comparing provider models."""

from __future__ import annotations

import asyncio
import time

import httpx

from ai.shared.config.settings import Settings


async def main() -> None:
    llm = Settings().llm
    models = (llm.model, "DeepSeek-V4-Flash-0731", "gemini-2.5-flash")
    endpoint = f"{llm.base_url.rstrip('/')}/chat/completions"
    async with httpx.AsyncClient(timeout=20) as client:
        for model in models:
            started = time.perf_counter()
            try:
                response = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {llm.default_api_key.get_secret_value()}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "Reply only OK"}],
                        "temperature": 0,
                        "max_tokens": 8,
                    },
                )
                print(
                    {
                        "model": model,
                        "status": response.status_code,
                        "latency_s": round(time.perf_counter() - started, 2),
                        "body": response.text.replace("\n", " ")[:300],
                    }
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    {
                        "model": model,
                        "type": type(exc).__name__,
                        "latency_s": round(time.perf_counter() - started, 2),
                        "error": str(exc)[:240],
                    }
                )


if __name__ == "__main__":
    asyncio.run(main())
