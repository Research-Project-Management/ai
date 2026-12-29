"""Probe configured LLM roles without printing credentials."""

import asyncio

from langchain_core.messages import HumanMessage

from ai.shared.config.settings import Settings
from ai.shared.llm.factory import build_chat_model


def main() -> None:
    settings = Settings()
    for role in ("orchestrator", "execution", "fallback"):
        try:
            model = build_chat_model(settings.llm, role=role, timeout=20)
            result = asyncio.run(model.ainvoke([HumanMessage(content="Trả lời một câu ngắn: OK")]))
            print({"role": role, "ok": True, "content": str(result.content)[:80]})
        except Exception as exc:  # noqa: BLE001
            print(
                {
                    "role": role,
                    "ok": False,
                    "type": type(exc).__name__,
                    "message": str(exc)[:240],
                }
            )


if __name__ == "__main__":
    main()
