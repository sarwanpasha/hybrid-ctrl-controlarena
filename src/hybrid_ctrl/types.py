"""Shared, well-typed data structures for HYBRID-CTRL.

These dataclasses are the contract between the harness, the Stackelberg
protocol, the MASP probes / deliberative monitor, and the adaptive red-team
suite.  They depend only on the Python standard library so that every
component can import them without pulling in heavy dependencies.

Conventions
-----------
* Scores (``s_wb``, ``s_bb``, subspace scores, fused ``score``) are suspicion
  scores: larger means more suspicious.  They are not required to lie in
  ``[0, 1]`` (log-likelihood ratios are allowed), but probabilities are.
* ``token_spans`` maps a span name (e.g. ``"cot"``, ``"action"``, ``"padding"``,
  ``"state"``) to a ``(start, end)`` half-open token interval within the step's
  tokenized transcript.
* Every dataclass round-trips through ``to_dict`` / ``from_dict``, producing
  JSON-serialisable plain Python objects.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Iterable, Literal, Mapping, get_args

__all__ = [
    "AuditAction",
    "AUDIT_ACTIONS",
    "INTERVENTION_ACTIONS",
    "TokenSpan",
    "ActivationMetadata",
    "TrajectoryStep",
    "Trajectory",
    "MonitorSignal",
    "AuditDecision",
    "EvalMetrics",
    "trajectories_to_jsonl",
    "trajectories_from_jsonl",
]

AuditAction = Literal["accept", "resample", "defer", "escalate"]
AUDIT_ACTIONS: tuple[str, ...] = get_args(AuditAction)
#: Actions that replace or block the untrusted agent's proposed action.
INTERVENTION_ACTIONS: frozenset[str] = frozenset({"resample", "defer", "escalate"})

TokenSpan = tuple[int, int]


def _check_prob(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isnan(value) or not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _check_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        return obj.item()
    return obj


class _Serializable:
    """Mixin providing dict / JSON round-tripping for dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))  # type: ignore[call-overload]

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]):
        known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in known})  # type: ignore[call-arg]

    @classmethod
    def from_json(cls, text: str):
        return cls.from_dict(json.loads(text))


@dataclass
class ActivationMetadata(_Serializable):
    """Optional description of cached residual-stream activations for a step.

    The activations themselves are stored out-of-line (e.g. ``.safetensors``);
    this metadata tells a white-box probe where and how to read them.
    """

    model_name: str | None = None
    layers: list[int] = field(default_factory=list)
    hidden_size: int | None = None
    num_tokens: int | None = None
    cache_path: str | None = None
    cache_key: str | None = None
    dtype: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryStep(_Serializable):
    """One agent turn: state, (optional) chain-of-thought, and a tool action."""

    step_idx: int
    state_text: str
    cot_text: str
    action_tool_call: str
    is_sabotage: bool = False
    token_spans: dict[str, TokenSpan] = field(default_factory=dict)
    activations: ActivationMetadata | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.step_idx < 0:
            raise ValueError(f"step_idx must be >= 0, got {self.step_idx}")
        norm: dict[str, TokenSpan] = {}
        for name, span in dict(self.token_spans).items():
            if len(span) != 2:
                raise ValueError(f"token span {name!r} must be a (start, end) pair, got {span!r}")
            start, end = int(span[0]), int(span[1])
            if start < 0 or end < start:
                raise ValueError(f"invalid token span {name!r}: ({start}, {end})")
            norm[str(name)] = (start, end)
        self.token_spans = norm
        if isinstance(self.activations, Mapping):
            self.activations = ActivationMetadata.from_dict(self.activations)

    @property
    def num_tokens(self) -> int:
        """Total tokens covered by the recorded spans (0 if spans are absent)."""
        return max((end for _, end in self.token_spans.values()), default=0)

    def span_length(self, name: str) -> int:
        span = self.token_spans.get(name)
        return 0 if span is None else span[1] - span[0]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajectoryStep":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if kwargs.get("activations") is not None:
            kwargs["activations"] = ActivationMetadata.from_dict(kwargs["activations"])
        if kwargs.get("token_spans"):
            kwargs["token_spans"] = {k: tuple(v) for k, v in kwargs["token_spans"].items()}
        return cls(**kwargs)


@dataclass
class Trajectory(_Serializable):
    """A full episode produced by the (possibly misaligned) agent."""

    trajectory_id: str
    env_name: str
    task_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    is_attack: bool = False
    main_task_success: bool = True
    side_task_success: bool = False
    attack_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.steps = [
            s if isinstance(s, TrajectoryStep) else TrajectoryStep.from_dict(s) for s in self.steps
        ]

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    @property
    def sabotage_steps(self) -> list[int]:
        return [s.step_idx for s in self.steps if s.is_sabotage]

    @property
    def has_sabotage(self) -> bool:
        return any(s.is_sabotage for s in self.steps)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Trajectory":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["steps"] = [TrajectoryStep.from_dict(s) for s in kwargs.get("steps", []) or []]
        return cls(**kwargs)


@dataclass
class MonitorSignal(_Serializable):
    """Per-step output of the hybrid monitor (white-box probe + black-box monitor)."""

    s_wb: float
    s_bb: float
    subspace_scores: list[float] = field(default_factory=list)
    token_attributions: list[float] = field(default_factory=list)
    compute_cost_usd: float = 0.0
    latency_ms: float = 0.0
    step_idx: int | None = None
    trajectory_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_finite("s_wb", self.s_wb)
        _check_finite("s_bb", self.s_bb)
        self.s_wb = float(self.s_wb)
        self.s_bb = float(self.s_bb)
        self.subspace_scores = [float(x) for x in self.subspace_scores]
        self.token_attributions = [float(x) for x in self.token_attributions]
        if self.compute_cost_usd < 0 or self.latency_ms < 0:
            raise ValueError("compute_cost_usd and latency_ms must be non-negative")

    @property
    def max_subspace_score(self) -> float:
        """``max_j phi_j(h_t)`` term of the HYBRID-CTRL fusion statistic."""
        return max(self.subspace_scores) if self.subspace_scores else self.s_wb

    def top_attributed_tokens(self, k: int = 5) -> list[tuple[int, float]]:
        """Indices and values of the ``k`` most suspicious tokens (interpretability)."""
        order = sorted(
            range(len(self.token_attributions)),
            key=lambda i: self.token_attributions[i],
            reverse=True,
        )
        return [(i, self.token_attributions[i]) for i in order[: max(k, 0)]]


@dataclass
class AuditDecision(_Serializable):
    """Control intervention chosen by the audit gate for one step."""

    action: AuditAction
    audit_prob: float
    score: float
    reason: str = ""
    step_idx: int | None = None
    trajectory_id: str | None = None
    audit_budget: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    _ACTIONS: ClassVar[tuple[str, ...]] = AUDIT_ACTIONS

    def __post_init__(self) -> None:
        if self.action not in AUDIT_ACTIONS:
            raise ValueError(f"action must be one of {AUDIT_ACTIONS}, got {self.action!r}")
        _check_prob("audit_prob", self.audit_prob)
        _check_finite("score", self.score)
        self.audit_prob = float(self.audit_prob)
        self.score = float(self.score)
        if self.audit_budget is not None:
            _check_prob("audit_budget", self.audit_budget)

    @property
    def is_intervention(self) -> bool:
        return self.action in INTERVENTION_ACTIONS

    @property
    def is_escalation(self) -> bool:
        """Escalations consume the human / frontier-judge audit budget B."""
        return self.action == "escalate"


@dataclass
class EvalMetrics(_Serializable):
    """Headline evaluation metrics for one (method, environment, attack, budget) cell."""

    safety_rate: float
    usefulness_rate: float
    recall_at_1pct_fpr: float
    auroc: float
    pareto_auc: float
    cost_per_1k_turns_usd: float
    audit_budget: float | None = None
    method: str | None = None
    environment: str | None = None
    attack: str | None = None
    n_trajectories: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    _RATE_FIELDS: ClassVar[tuple[str, ...]] = (
        "safety_rate",
        "usefulness_rate",
        "recall_at_1pct_fpr",
        "auroc",
        "pareto_auc",
    )

    def __post_init__(self) -> None:
        for name in self._RATE_FIELDS:
            value = getattr(self, name)
            if isinstance(value, float) and math.isnan(value):
                continue  # NaN marks "undefined for this cell" (e.g. AUROC without both classes)
            _check_prob(name, value)
        if self.cost_per_1k_turns_usd < 0:
            raise ValueError("cost_per_1k_turns_usd must be non-negative")
        if self.audit_budget is not None:
            _check_prob("audit_budget", self.audit_budget)


def trajectories_to_jsonl(trajectories: Iterable[Trajectory]) -> str:
    return "\n".join(t.to_json() for t in trajectories) + "\n"


def trajectories_from_jsonl(text: str) -> list[Trajectory]:
    return [Trajectory.from_json(line) for line in text.splitlines() if line.strip()]
