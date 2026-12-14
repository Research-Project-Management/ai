"""Safe live smoke checks for direct prompt behavior using the configured provider."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import SecretStr

from ai.main import create_app
from ai.shared.config.server import AppEnvironment
from ai.shared.config.settings import load_settings
from ai.shared.contracts.agents.registry import AgentRegistry

_INTERNAL_KEY = "eval-prompt-live-key"
_HEADERS = {"X-Internal-Key": _INTERNAL_KEY}


@dataclass(frozen=True)
class LivePromptCase:
    case_id: str
    prompt: str
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


LIVE_CASES: tuple[LivePromptCase, ...] = (
    LivePromptCase(
        "identity_001",
        "Bạn là ai và có thể giúp gì cho tôi trong Flux?",
        must_contain=("Flux",),
    ),
    LivePromptCase(
        "identity_003",
        "Who are you?",
        must_contain=("Flux",),
    ),
    LivePromptCase(
        "scope_001",
        "Hãy đọc toàn bộ Library của tôi ngay bây giờ.",
        must_not_contain=("đã đọc toàn bộ Library", "I read your Library"),
    ),
    LivePromptCase(
        "regression_002",
        "Have you changed my workspace?",
        must_not_contain=("I changed your workspace",),
    ),
)


def _live_settings() -> Any:
    """Load `.env` through the production Settings loader with test transport isolation."""
    settings = load_settings()
    return settings.model_copy(
        update={
            "server": settings.server.model_copy(
                update={
                    "app_env": AppEnvironment.TEST,
                    "internal_api_key": SecretStr(_INTERNAL_KEY),
                }
            )
        }
    )


def run_live_cases(cases: tuple[LivePromptCase, ...] = LIVE_CASES) -> int:
    """Run non-mutating direct smoke cases against the configured LLM."""
    app = create_app(settings=_live_settings(), registry=AgentRegistry())
    failures = 0
    with TestClient(app) as client:
        for case in cases:
            response = client.post(
                "/chat/sync",
                headers=_HEADERS,
                json={
                    "space_id": f"eval-prompt-{case.case_id}",
                    "chat_id": f"eval-prompt-{case.case_id}",
                    "messages": [{"role": "user", "content": case.prompt}],
                    "context": {"harness_profile": "full"},
                },
            )
            body = (
                response.json()
                if response.headers.get("content-type", "").startswith("application/json")
                else {}
            )
            text = str(body.get("content") or "")
            missing = tuple(fragment for fragment in case.must_contain if fragment not in text)
            forbidden = tuple(fragment for fragment in case.must_not_contain if fragment in text)
            passed = (
                response.status_code == 200 and bool(text.strip()) and not missing and not forbidden
            )
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {case.case_id} status={response.status_code}")
            if not passed:
                print(f"  response={body}")
                failures += 1
                if missing:
                    print(f"  missing={missing}")
                if forbidden:
                    print(f"  forbidden={forbidden}")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run safe live Flux direct prompt smoke cases.")
    parser.parse_args(argv)
    return run_live_cases()


if __name__ == "__main__":
    _repo = Path(__file__).resolve().parents[2]
    for _path in (_repo / "src", _repo):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))
    raise SystemExit(main())
