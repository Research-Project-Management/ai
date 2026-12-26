"""Static identity metadata for the experiment agent."""

from ai.shared.contracts.agents.registry import AgentName

AGENT_NAME = AgentName.EXPERIMENT.value
AGENT_DESCRIPTION = (
    "Manages Flux scientific experiments, hypotheses, runs, time-series metrics, logs, "
    "evaluations, deterministic multi-seed statistics (Welford, Ablation, Pareto, Power/TOST, "
    "Rliable IQM), LaTeX table/figure/macro exports & page sync, versioned CAS "
    "artifacts with run lineage, protocols, hyperparameter sweeps, and reproducibility capsules."
)
AGENT_CAPABILITIES = (
    "experiment_tracking",
    "run_telemetry",
    "statistical_rigor",
    "latex_page_export",
    "artifact_lineage",
    "reproducibility_governance",
    "hitl_actions",
)

__all__ = ["AGENT_CAPABILITIES", "AGENT_DESCRIPTION", "AGENT_NAME"]
