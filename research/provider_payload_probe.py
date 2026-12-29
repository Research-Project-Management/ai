"""Compare minimal OpenAI-compatible generation payloads for the configured default model."""

from __future__ import annotations

import asyncio
import time

import httpx

from ai.shared.config.settings import Settings


async def main() -> None:
    llm = Settings().llm
    endpoint = f"{llm.base_url.rstrip('/')}/chat/completions"
    base = {"model": llm.model, "messages": [{"role": "user", "content": "Reply only OK"}]}
    cases = {
        "minimal": base,
        "temperature": {**base, "temperature": 0},
        "max_tokens": {**base, "max_tokens": 8},
        "max_completion_tokens": {**base, "max_completion_tokens": 8},
        "temperature_and_max_tokens": {**base, "temperature": 0, "max_tokens": 8},
    }
    async with httpx.AsyncClient(timeout=15) as client:
        for name, payload in cases.items():
            started = time.perf_counter()
            try:
                response = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {llm.default_api_key.get_secret_value()}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                print(
                    {
                        "case": name,
                        "status": response.status_code,
                        "latency_s": round(time.perf_counter() - started, 2),
                        "body": response.text.replace("\n", " ")[:240],
                    }
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    {
                        "case": name,
                        "type": type(exc).__name__,
                        "latency_s": round(time.perf_counter() - started, 2),
                        "error": str(exc)[:240],
                    }
                )


if __name__ == "__main__":
    asyncio.run(main())
