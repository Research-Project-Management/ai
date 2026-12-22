"""List models visible to one configured provider key via raw HTTP."""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

import httpx

from ai.shared.config.settings import Settings


async def main() -> None:
    config = Settings().llm
    url = f"{config.base_url.rstrip('/')}/models"
    key = config.default_api_key.get_secret_value()
    print({"host": urlparse(config.base_url).hostname, "key_present": bool(key), "path": "/models"})
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(url, headers={"Authorization": f"Bearer {key}"})
        print({"status": response.status_code, "content_type": response.headers.get("content-type")})
        payload = response.json()
        models = payload.get("data", []) if isinstance(payload, dict) else []
        ids = [str(item.get("id")) for item in models if isinstance(item, dict) and item.get("id")]
        print({"model_count": len(ids), "models": ids})
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        cause = exc.__cause__ or exc.__context__
        print({"ok": False, "error": type(exc).__name__, "cause": type(cause).__name__ if cause else None, "message": str(exc)[:300]})


if __name__ == "__main__":
    asyncio.run(main())
