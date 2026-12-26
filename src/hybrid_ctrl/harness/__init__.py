"""HYBRID-CTRL evaluation harness: environments, metrics, solvers, runner."""

from hybrid_ctrl.harness.environments import (
    ENVIRONMENT_SPECS,
    EpisodeDataset,
    EnvironmentSpec,
    generate_synthetic_episodes,
    get_environment_spec,
    list_environments,
    load_environment,
)
from hybrid_ctrl.harness.inspect_solver import backend_info, hybrid_ctrl_solver
from hybrid_ctrl.harness.metrics import (
    DEFAULT_AUDIT_BUDGETS,
    auroc,
    iso_frontier,
    recall_at_fpr,
    safety_usefulness_pareto_auc,
    surrogate_probe_transfer_drop,
)
from hybrid_ctrl.harness.runner import load_config, run_experiment

__all__ = [
    "ENVIRONMENT_SPECS",
    "EpisodeDataset",
    "EnvironmentSpec",
    "generate_synthetic_episodes",
    "get_environment_spec",
    "list_environments",
    "load_environment",
    "backend_info",
    "hybrid_ctrl_solver",
    "DEFAULT_AUDIT_BUDGETS",
    "auroc",
    "iso_frontier",
    "recall_at_fpr",
    "safety_usefulness_pareto_auc",
    "surrogate_probe_transfer_drop",
    "load_config",
    "run_experiment",
]
