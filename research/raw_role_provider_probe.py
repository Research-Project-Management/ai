"""Probe each configured primary role without the AI service router."""

import asyncio

import httpx

from ai.shared.config.settings import Settings


async def main() -> None:
    llm = Settings().llm
    roles = (
        ("default", llm.model, llm.default_api_key.get_secret_value()),
        ("orchestrator", llm.effective_orchestrator_model, llm.orchestrator_api_key.get_secret_value()),
        ("execution", llm.effective_execution_model, llm.execution_api_key.get_secret_value()),
    )
    url = f"{llm.base_url.rstrip('/')}/chat/completions"
    async with httpx.AsyncClient(timeout=max(llm.attempt_timeout_seconds, 30.0)) as client:
        for role, model, key in roles:
            try:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "Reply only OK"}],
                        "temperature": 0,
                        "max_tokens": 8,
                    },
                )
                print(
                    {
                        "role": role,
                        "model": model,
                        "status": response.status_code,
                        "body": response.text.replace("\n", " ")[:500],
                    }
                )
            except Exception as exc:  # noqa: BLE001
                print({"role": role, "model": model, "type": type(exc).__name__, "error": str(exc)[:300]})


if __name__ == "__main__":
    asyncio.run(main())
