"""Canonical timeout failures."""


class DeadlineExceeded(TimeoutError):
    """The request budget was exhausted before an operation could complete."""


class TimeoutExceeded(TimeoutError):
    """A bounded operation exceeded its local timeout inside the request budget."""


__all__ = ["DeadlineExceeded", "TimeoutExceeded"]
