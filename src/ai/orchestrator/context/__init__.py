"""The orchestration context spine.

The pipeline is intentionally small and ordered:

``resolve -> plan -> select -> compact -> update``

Only ``resolve`` creates canonical business context. The other modules are
projections or policies and must not merge authoritative scope.
"""

__all__ = ()
