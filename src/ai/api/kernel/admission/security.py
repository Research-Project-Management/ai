"""HTTP authentication and bearer-token extraction."""

import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from ai.api.kernel.admission.dependencies import get_server_config
from ai.shared.config.server import ServerConfig


def verify_internal_key(
    server_cfg: Annotated[ServerConfig, Depends(get_server_config)],
    x_internal_key: Annotated[str | None, Header(alias="X-Internal-Key")] = None,
) -> None:
    """Validate the shared internal API key when configured."""
    expected = server_cfg.internal_api_key.get_secret_value().strip()
    if not expected:
        return
    provided = (x_internal_key or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid internal API key")


def verify_metrics_key(
    request: Request,
    server_cfg: Annotated[ServerConfig, Depends(get_server_config)],
    x_internal_key: Annotated[str | None, Header(alias="X-Internal-Key")] = None,
) -> None:
    """Validate the internal key from a header or Prometheus bearer token."""
    expected = server_cfg.internal_api_key.get_secret_value().strip()
    if not expected:
        return
    provided = (x_internal_key or "").strip() or extract_bearer_token(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid internal API key")


def extract_bearer_token(request: Request) -> str:
    """Extract a bearer token from the Authorization header."""
    value = request.headers.get("authorization", "").strip()
    return value[7:].strip() if value[:7].lower() == "bearer " else ""
