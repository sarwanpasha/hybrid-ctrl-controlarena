"""HYBRID-CTRL: game-theoretic hybrid monitor cascades for AI control.

Subpackages
-----------
* ``hybrid_ctrl.types`` - shared dataclasses (trajectories, monitor signals,
  audit decisions, metrics).
* ``hybrid_ctrl.harness`` - environment loaders, metrics, Inspect AI /
  ControlArena solver adapter, and the config-driven experiment runner.
"""

from hybrid_ctrl.types import (
    ActivationMetadata,
    AuditDecision,
    EvalMetrics,
    MonitorSignal,
    Trajectory,
    TrajectoryStep,
)

__version__ = "0.1.0"

__all__ = [
    "ActivationMetadata",
    "AuditDecision",
    "EvalMetrics",
    "MonitorSignal",
    "Trajectory",
    "TrajectoryStep",
    "__version__",
]
