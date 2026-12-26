"""SOTA Baseline Monitors and HYBRID-CTRL Reference Monitor.

Implements all 6 SOTA baselines from the HYBRID-CTRL benchmark specification:
  1. ActionOnlyFrontierMonitor (action-only prompted frontier monitor)
  2. CoTActionMonitor (CoT + action prompted monitor)
  3. FIBSMeanPooledProbe (FAR.AI Telling FIBS, arXiv:2610.12445)
  4. RonchettiHardenedProbe (Ronchetti 3-layer hardened probe, arXiv:2612.32344)
  5. DeliberativeActionMonitor (MATS/Apollo deliberative action monitor, arXiv:2605.29601)
  6. FixedThresholdCascadeMonitor (standard fixed-threshold deferral, arXiv:2511.02997)

Plus:
  - HybridCtrlReferenceMonitor (MASP + Deliberative Action Monitor + Stackelberg
    Randomized-Audit Control Protocol) for standalone verification and comparison.
"""

from .monitors import (
    LLMBackendHook,
    BaseMonitor,
    ActionOnlyFrontierMonitor,
    CoTActionMonitor,
    FIBSMeanPooledProbe,
    RonchettiHardenedProbe,
    DeliberativeActionMonitor,
    FixedThresholdCascadeMonitor,
    OrthogonalMASPNet,
    HybridCtrlReferenceMonitor,
    build_all_baselines,
)

__all__ = [
    "LLMBackendHook",
    "BaseMonitor",
    "ActionOnlyFrontierMonitor",
    "CoTActionMonitor",
    "FIBSMeanPooledProbe",
    "RonchettiHardenedProbe",
    "DeliberativeActionMonitor",
    "FixedThresholdCascadeMonitor",
    "OrthogonalMASPNet",
    "HybridCtrlReferenceMonitor",
    "build_all_baselines",
]
