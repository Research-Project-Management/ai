"""LLM provider and fallback configuration."""

from typing import Literal, cast

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase, validate_http_url

ModelRoleName = Literal[
    "default",
    "orchestrator",
    "agent",
    "fallback",
    "specialist",
    "control",
    "response",
]
_REASONING_MODEL_TOKENS = ("gpt-oss", "o1", "o3", "o4", "deepseek-r1", "qwq", "qwen3")


def supports_reasoning_effort(model_name: str) -> bool:
    """Return True for model families that accept OpenAI-compatible `reasoning_effort`."""
    lowered = model_name.strip().lower()
    return any(tok in lowered for tok in _REASONING_MODEL_TOKENS)


class LLMConfig(EnvConfigBase):
    """OpenAI-compatible primary LLM and fallback provider configuration."""

    model_config = SettingsConfigDict(env_prefix="LLM_")

    base_url: str = ""
    api_key: SecretStr = Field(default=SecretStr(""))
    extra_api_keys: SecretStr = Field(default=SecretStr(""))
    model: str = Field(default="tozpie-1.0-flash", min_length=1)
    orchestrator_model: str = ""
    orchestrator_base_url: str = ""
    orchestrator_api_key: SecretStr = Field(default=SecretStr(""))
    agent_model: str = ""
    agent_base_url: str = ""
    agent_api_key: SecretStr = Field(default=SecretStr(""))
    reasoning_effort: str = ""
    orchestrator_reasoning_effort: str = "low"
    agent_reasoning_effort: str = "low"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # `timeout_seconds` is the total gateway deadline. Provider attempts must
    # be shorter so a configured fallback still has time to run.
    attempt_timeout_seconds: float = Field(default=15.0, gt=0.0, le=300.0)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_concurrent_requests: int = Field(default=0, ge=0, le=512)
    max_tokens: int = Field(default=0, ge=0, le=32768)
    reasoning_max_tokens: int = Field(default=800, ge=0, le=32768)
    model_catalog_json: str = ""

    fallback_base_url: str = ""
    fallback_api_key: SecretStr = Field(default=SecretStr(""))
    fallback_model: str = ""
    fallback_max_retries: int = Field(default=1, ge=0, le=10)

    @property
    def effective_orchestrator_model(self) -> str:
        return self.orchestrator_model.strip() or self.model

    @property
    def effective_agent_model(self) -> str:
        return self.agent_model.strip() or self.model

    @property
    def effective_default_model(self) -> str:
        return self.model

    @property
    def effective_fallback_model(self) -> str:
        return self.fallback_model.strip() or self.model

    def effective_base_url(self, role: ModelRoleName = "default") -> str:
        """Return role-specific base URL if set, otherwise fall back to primary `base_url`."""
        if role in {"fallback"}:
            return self.fallback_base_url.strip() or self.base_url.strip()
        role_url = {
            "orchestrator": self.orchestrator_base_url,
            "agent": self.agent_base_url,
        }.get(role, "")
        return role_url.strip() or self.base_url.strip()

    def role_api_key_pool(
        self,
        role: ModelRoleName = "default",
    ) -> tuple[SecretStr, ...]:
        """Return role-specific key when configured, otherwise fall back to `api_key_pool`."""
        if role == "fallback":
            raw_fallback = self.fallback_api_key.get_secret_value().strip()
            return (SecretStr(raw_fallback),) if raw_fallback else self.api_key_pool
        role_key = {
            "orchestrator": self.orchestrator_api_key,
            "agent": self.agent_api_key,
        }.get(role)
        if role_key is not None:
            raw = role_key.get_secret_value().strip()
            if raw:
                return (SecretStr(raw),)
        return self.api_key_pool

    def effective_reasoning_effort(self, role: ModelRoleName, model_name: str) -> str | None:
        """Return OpenAI-compatible `reasoning_effort` for `role` when applicable to `model_name`."""
        # Accept the pre-role-split names used by older callers while the
        # canonical runtime uses default/orchestrator/agent/fallback.
        role = cast(
            ModelRoleName,
            {
                "specialist": "agent",
                "control": "orchestrator",
                "response": "default",
            }.get(role, role),
        )
        is_reasoning = supports_reasoning_effort(model_name)
        if role == "orchestrator":
            effort = self.orchestrator_reasoning_effort.strip().lower() if is_reasoning else ""
        elif role == "agent":
            effort = self.agent_reasoning_effort.strip().lower() if is_reasoning else ""
        elif role == "fallback":
            effort = self.reasoning_effort.strip().lower() if is_reasoning else ""
        else:
            effort = self.reasoning_effort.strip().lower()
        if not effort:
            return None
        # Qwen3 hybrid-thinking endpoints accept binary `"none" | "default"` (ignoring `"low"`).
        if "qwen3" in model_name.strip().lower() and effort == "low":
            return "none"
        return effort

    @property
    def parsed_extra_api_keys(self) -> tuple[SecretStr, ...]:
        raw = self.extra_api_keys.get_secret_value()
        if not raw.strip():
            return ()
        return tuple(SecretStr(part.strip()) for part in raw.split(",") if part.strip())

    @property
    def api_key_pool(self) -> tuple[SecretStr, ...]:
        """Return deduplicated primary + extra API keys in configured order."""
        seen: set[str] = set()
        pool: list[SecretStr] = []
        primary_raw = self.api_key.get_secret_value().strip() or "not-set"
        seen.add(primary_raw)
        pool.append(SecretStr(primary_raw))
        for extra in self.parsed_extra_api_keys:
            val = extra.get_secret_value().strip()
            if val and val not in seen:
                seen.add(val)
                pool.append(SecretStr(val))
        return tuple(pool)

    @property
    def has_fallback(self) -> bool:
        return bool(self.fallback_api_key.get_secret_value().strip())

    @field_validator(
        "base_url",
        "fallback_base_url",
        "orchestrator_base_url",
        "agent_base_url",
    )
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        return validate_http_url(value, label="LLM base URL")


__all__ = ["LLMConfig", "ModelRoleName", "supports_reasoning_effort"]
