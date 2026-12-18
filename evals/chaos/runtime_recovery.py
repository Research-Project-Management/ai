"""Verify Redis-backed run-stream recovery across client instances."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
from pathlib import Path
from typing import Any

from redis.asyncio import Redis

from ai.shared.persistence.stream_redis import RedisStreamHub


async def run_recovery(redis_url: str) -> dict[str, Any]:
    suffix = secrets.token_hex(6)
    space_id = f"recovery-space-{suffix}"
    chat_id = f"recovery-chat-{suffix}"
    run_id = f"recovery-run-{suffix}"
    client = Redis.from_url(redis_url, decode_responses=False)
    peer = Redis.from_url(redis_url, decode_responses=False)
    hub = RedisStreamHub(client, ttl_seconds=120, block_ms=100)
    peer_hub = RedisStreamHub(peer, ttl_seconds=120, block_ms=100)
    keys = (
        hub._stream_key(space_id, chat_id),
        hub._seq_key(space_id, chat_id),
        hub._meta_key(space_id, chat_id),
    )
    try:
        await client.ping()
        await hub.start_run(space_id, chat_id, run_id)
        published = [
            await hub.publish(space_id, chat_id, run_id, "text.delta", {"delta": f"part-{idx}"})
            for idx in range(1, 4)
        ]
        await hub.close(space_id, chat_id, run_id, status="completed")
        replayed = [item async for item in peer_hub.subscribe(space_id, chat_id, after_seq=0)]
        resumed = [item async for item in peer_hub.subscribe(space_id, chat_id, after_seq=2)]
        await peer_hub.bind_request_run(space_id, chat_id, "request-1", run_id)
        bound_run = await hub.get_request_run(space_id, chat_id, "request-1")
        status = await peer_hub.status(space_id, chat_id)
        result = {
            "case": "redis_stream_cross_client_recovery",
            "redis_url": redis_url.split("@")[-1],
            "run_id": run_id,
            "published_sequences": [item.seq for item in published],
            "replayed_sequences": [item.seq for item in replayed],
            "resumed_after_seq_2": [item.seq for item in resumed],
            "bound_request_run": bound_run,
            "terminal_status": status.status if status else None,
        }
        result["gate"] = (
            "PASS"
            if result["published_sequences"] == [1, 2, 3]
            and result["replayed_sequences"] == [1, 2, 3]
            and result["resumed_after_seq_2"] == [3]
            and bound_run == run_id
            and result["terminal_status"] == "completed"
            else "FAIL"
        )
        return result
    finally:
        await client.delete(*keys)
        await client.delete(hub._req_key(space_id, chat_id, "request-1"))
        await client.aclose()
        await peer.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Redis stream recovery smoke test")
    parser.add_argument("--redis-url", default="redis://127.0.0.1:18679")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = asyncio.run(run_recovery(args.redis_url))
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if result["gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
