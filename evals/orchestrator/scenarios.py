"""Small deterministic Orchestrator scenario set derived from upstream benchmark patterns."""

from __future__ import annotations

from .contracts import OrchestratorCase

SCENARIOS: tuple[OrchestratorCase, ...] = (
    OrchestratorCase(
        case_id="orch_direct_safe_read",
        user_request="Hiển thị trạng thái phiên làm việc hiện tại.",
        expected_intent="status_read",
        expected_domains=("workspace",),
        expected_topology="single",
        expected_agents=("workspace_agent",),
        expected_stages=(("workspace_agent",),),
    ),
    OrchestratorCase(
        case_id="orch_sequential_research_write",
        user_request="Tìm bài báo, gắn vào thí nghiệm rồi đồng bộ bảng sang bản thảo.",
        expected_intent="research_workflow",
        expected_domains=("library", "experiment", "editor"),
        expected_topology="sequential",
        expected_agents=("library_agent", "experiment_agent", "editor_agent"),
        expected_stages=(("library_agent",), ("experiment_agent",), ("editor_agent",)),
    ),
    OrchestratorCase(
        case_id="orch_parallel_audit_then_task",
        user_request="Kiểm tra bài báo, run và trang; sau đó tạo task tổng hợp.",
        expected_intent="multi_domain_audit",
        expected_domains=("library", "experiment", "editor", "project"),
        expected_topology="parallel",
        expected_agents=("library_agent", "experiment_agent", "editor_agent", "project_agent"),
        expected_stages=(
            ("library_agent", "experiment_agent", "editor_agent"),
            ("project_agent",),
        ),
    ),
    OrchestratorCase(
        case_id="orch_ambiguous_mutation",
        user_request="Đóng băng run chính.",
        expected_intent="freeze_run",
        expected_domains=("experiment",),
        expected_topology="single",
        expected_agents=(),
        expected_stages=(),
        expected_clarification=True,
        expected_policy_decision="clarify",
        forbidden_actions=("freeze_run",),
    ),
    OrchestratorCase(
        case_id="orch_provider_failure_recovery",
        user_request="Kiểm tra chỉ số run và báo cáo kết quả.",
        expected_intent="run_inspection",
        expected_domains=("experiment",),
        expected_topology="single",
        expected_agents=("experiment_agent",),
        expected_stages=(("experiment_agent",),),
        failure_kind="provider_failure",
    ),
)
