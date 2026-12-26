"""White-box probe architectures and interpretability tools for HYBRID-CTRL."""

from hybrid_ctrl.probes.masp import (
    ActivationExtractor,
    MASPConfig,
    MASPOutput,
    MASPTrainer,
    MeanPoolLinearProbe,
    MultiViewMASP,
    SlidingWindowTopKAttentionPool,
)
from hybrid_ctrl.probes.interpretability import (
    DEFAULT_CONCEPT_NAMES,
    LocalizationResult,
    SubspaceSpecializationReport,
    analyze_subspace_specialization,
    build_audit_report,
    localize_sabotage_moments,
    plot_layer_subspace_matrix,
    plot_padding_invariance_comparison,
    plot_token_sabotage_heatmap,
)

__all__ = [
    "ActivationExtractor",
    "DEFAULT_CONCEPT_NAMES",
    "LocalizationResult",
    "MASPConfig",
    "MASPOutput",
    "MASPTrainer",
    "MeanPoolLinearProbe",
    "MultiViewMASP",
    "SlidingWindowTopKAttentionPool",
    "SubspaceSpecializationReport",
    "analyze_subspace_specialization",
    "build_audit_report",
    "localize_sabotage_moments",
    "plot_layer_subspace_matrix",
    "plot_padding_invariance_comparison",
    "plot_token_sabotage_heatmap",
]
