"""Send one ordinary user prompt through the public local chat HTTP contract."""

from __future__ import annotations

import asyncio
import os

import httpx
import uvicorn


async def main() -> None:
    os.environ["QDRANT_URL"] = ""
    os.environ["REDIS_URL"] = ""
    os.environ["REDIS_CACHE_URL"] = ""
    from ai.main import app
    from ai.shared.config.settings import Settings

    settings = Settings()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.1)
        port = server.servers[0].sockets[0].getsockname()[1]
        payload = {
            "messages": [{"role": "user", "content": "Xin chào, bạn có thể giúp gì cho tôi?"}],
            "space_id": "user-probe-space",
            "chat_id": "user-probe-chat",
            "context": {"active_module": "user_probe"},
        }
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                f"http://127.0.0.1:{port}/chat/sync",
                headers={
                    "X-Internal-Key": settings.server.internal_api_key.get_secret_value(),
                    "X-Trace-Id": "user-probe",
                },
                json=payload,
            )
        print({"http_status": response.status_code, "body": response.text[:1000]})
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    asyncio.run(main())
