"""Static identity metadata for the project agent."""

from ai.shared.contracts.agents.registry import AgentName

AGENT_NAME = AgentName.PROJECT.value
AGENT_DESCRIPTION = (
    "Manages Flux research projects, Kanban work items, assignments, labels, comments, "
    "team members, workload KPIs, overdue tracking, project health audits, milestones, "
    "status updates, and activity feeds."
)
AGENT_CAPABILITIES = (
    "project_overview",
    "work_item_crud",
    "team_management",
    "workload_analytics",
    "health_audit",
    "hitl_actions",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
