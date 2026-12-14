"""Stable keys for safe task retries and duplicate delivery suppression."""

from hashlib import sha256


def task_attempt_key(run_id: str, task_id: str, attempt: int) -> str:
    """Return a deterministic key for one logical task attempt."""
    if not run_id.strip() or not task_id.strip() or attempt < 1:
        raise ValueError("run_id, task_id and a positive attempt are required")
    raw = f"{run_id.strip()}:{task_id.strip()}:{attempt}".encode()
    return f"attempt_{sha256(raw).hexdigest()[:24]}"


__all__ = ["task_attempt_key"]
