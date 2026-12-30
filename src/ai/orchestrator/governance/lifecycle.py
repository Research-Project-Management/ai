"""Compatibility imports for the canonical Governance audit seam.

New code should import from :mod:`ai.orchestrator.governance.audit`.  This
module remains temporarily so existing integrations do not break during the
Governance reorganization.
"""

from __future__ import annotations

from .audit import admission_event, execution_event, output_event, routing_event

__all__ = ["admission_event", "execution_event", "output_event", "routing_event"]
