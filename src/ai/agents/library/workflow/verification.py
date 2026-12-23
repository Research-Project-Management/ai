"""Workflow-level verification of tool observations."""

from __future__ import annotations


def verify_observations(observations: list[dict[str, object]]) -> tuple[bool, str | None]:
    """Fail closed when an executed batch has no successful postcondition evidence."""
    if not observations:
        return False, "No tool observation was produced"
    errors = [
        str(item.get("error") or "tool failed")
        for item in observations
        if item.get("status") != "ok"
    ]
    if errors:
        return False, "; ".join(errors[:3])
    missing_data = [str(item.get("tool") or "tool") for item in observations if "data" not in item]
    if missing_data:
        return False, f"Missing postcondition data for: {', '.join(missing_data)}"
    return True, None


__all__ = ["verify_observations"]
