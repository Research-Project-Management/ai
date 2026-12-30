"""Scoped fixtures for full-stack HTTP/SSE integration tests.

The integration tier owns the expensive application lifecycle.  Unit tests must
not import these fixtures, which keeps the fast tier independent of FastAPI,
Qdrant, and ASGI transport setup.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from tests.support.settings import build_settings
from tests.support.sse import parse_sse


@pytest.fixture
def integration_settings():
    """Return a fresh hermetic baseline for an integration scenario."""
    return build_settings(internal_api_key="test-key")


@pytest.fixture
def integration_headers() -> dict[str, str]:
    """Return the canonical internal-auth header for integration requests."""
    return {"X-Internal-Key": "test-key"}


@pytest.fixture
def sse_events() -> Callable[[str], list[tuple[str, dict[str, Any]]]]:
    """Expose the canonical SSE parser at the integration seam."""
    return parse_sse
