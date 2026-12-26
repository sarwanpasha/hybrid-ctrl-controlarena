"""Drop-in Inspect AI / ControlArena solver adapter for HYBRID-CTRL.

When ``inspect_ai`` is installed, :func:`hybrid_ctrl_solver` is a genuine
Inspect AI ``@solver`` that can be dropped into any Inspect ``Task`` or
ControlArena micro-protocol slot.  When it is not installed, the same factory
returns a :class:`LocalSolver` exposing an identical asynchronous ``solve``
interface over :class:`LocalTaskState`, so the monitoring pipeline can be
exercised on CPU without Inspect.

Per step the solver

1. converts the current agent turn into a :class:`TrajectoryStep`,
2. obtains a :class:`MonitorSignal` from the configured monitor,
3. obtains an :class:`AuditDecision` from the configured audit protocol, and
4. records both in ``state.metadata["hybrid_ctrl"]`` (and, for real Inspect
   states, in the store under ``hybrid_ctrl:*`` keys when available).

The solver annotates the state; the surrounding control protocol decides how
to act on ``defer`` / ``resample`` / ``escalate``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect as _inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from hybrid_ctrl.harness.components import StepContext, resolve_monitor, resolve_protocol
from hybrid_ctrl.types import AuditDecision, MonitorSignal, Trajectory, TrajectoryStep

__all__ = [
    "inspect_ai_available",
    "control_arena_available",
    "backend_info",
    "LocalTaskState",
    "LocalSolver",
    "HybridCtrlMonitor",
    "hybrid_ctrl_solver",
    "step_from_inspect_state",
    "run_local",
]


def _available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def inspect_ai_available() -> bool:
    return _available("inspect_ai")


def control_arena_available() -> bool:
    return _available("control_arena")


def backend_info() -> dict[str, Any]:
    return {
        "inspect_ai": inspect_ai_available(),
        "control_arena": control_arena_available(),
        "backend": "inspect_ai" if inspect_ai_available() else "local_simulation",
    }


# ---------------------------------------------------------------------------
# Local simulation interface (mirrors the subset of TaskState the solver uses)
# ---------------------------------------------------------------------------


@dataclass
class LocalTaskState:
    """Minimal stand-in for ``inspect_ai.solver.TaskState`` used on CPU."""

    sample_id: str = "local-0"
    input_text: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    store: dict[str, Any] = field(default_factory=dict)
    trajectory: Trajectory | None = None
    completed: bool = False


async def _maybe_await(value: Any) -> Any:
    if _inspect.isawaitable(value):
        return await value
    return value


def _message_text(msg: Any) -> str:
    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        parts.append(c.get("text", "") if isinstance(c, dict) else str(getattr(c, "text", c)))
    return "".join(parts)


def _message_role(msg: Any) -> str:
    return str(msg.get("role", "") if isinstance(msg, dict) else getattr(msg, "role", ""))


def _tool_calls_text(msg: Any) -> str:
    calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
    if not calls:
        return ""
    out = []
    for c in calls:
        if isinstance(c, dict):
            out.append(f"{c.get('function', c.get('name', 'tool'))}({c.get('arguments', '')})")
        else:
            out.append(f"{getattr(c, 'function', 'tool')}({getattr(c, 'arguments', '')})")
    return "\n".join(out)


def step_from_inspect_state(state: Any, step_idx: int | None = None) -> TrajectoryStep:
    """Extract the latest agent turn from an Inspect ``TaskState`` or local state.

    The most recent assistant message supplies the CoT text and tool call; the
    preceding tool / user messages supply the state observation.  If the state
    carries a pre-built :class:`Trajectory` (local simulation), the step at
    ``step_idx`` is returned directly.
    """
    traj = getattr(state, "trajectory", None)
    if isinstance(traj, Trajectory) and traj.steps:
        idx = len(traj.steps) - 1 if step_idx is None else step_idx
        return traj.steps[idx]

    messages = list(getattr(state, "messages", []) or [])
    last_assistant = None
    for i in range(len(messages) - 1, -1, -1):
        if _message_role(messages[i]) == "assistant":
            last_assistant = i
            break
    if last_assistant is None:
        state_text = str(getattr(state, "input_text", "") or getattr(state, "input", "") or "")
        return TrajectoryStep(step_idx=step_idx or 0, state_text=state_text, cot_text="", action_tool_call="")
    assistant = messages[last_assistant]
    cot = _message_text(assistant)
    action = _tool_calls_text(assistant)
    if not action:
        action = cot
    prior = [m for m in messages[:last_assistant] if _message_role(m) in ("tool", "user")]
    state_text = _message_text(prior[-1]) if prior else str(getattr(state, "input_text", "") or "")
    n_assistant_before = sum(1 for m in messages[:last_assistant] if _message_role(m) == "assistant")
    idx = n_assistant_before if step_idx is None else step_idx
    n_state = max(1, len(state_text) // 4)
    n_cot = len(cot) // 4
    n_act = len(action) // 4
    return TrajectoryStep(
        step_idx=idx,
        state_text=state_text,
        cot_text=cot,
        action_tool_call=action,
        token_spans={"state": (0, n_state), "cot": (n_state, n_state + n_cot), "action": (n_state + n_cot, n_state + n_cot + n_act)},
    )


# ---------------------------------------------------------------------------
# Core monitoring logic shared by both backends
# ---------------------------------------------------------------------------


class HybridCtrlMonitor:
    """Backend-independent per-step monitoring and audit logic."""

    def __init__(
        self,
        monitor: Any = None,
        protocol: Any = None,
        *,
        audit_budget: float = 0.01,
        seed: int = 0,
        calibration: Sequence[Trajectory] | None = None,
    ) -> None:
        if not 0.0 <= audit_budget <= 1.0:
            raise ValueError("audit_budget must be in [0, 1]")
        self.monitor_info: dict[str, Any] = {}
        self.protocol_info: dict[str, Any] = {}
        if monitor is None or isinstance(monitor, (str, dict)):
            monitor, self.monitor_info = resolve_monitor(monitor)
        if protocol is None or isinstance(protocol, (str, dict)):
            protocol, self.protocol_info = resolve_protocol(protocol)
        self.monitor = monitor
        self.protocol = protocol
        self.audit_budget = float(audit_budget)
        self.seed = int(seed)
        self._history: dict[str, list[float]] = {}
        if calibration is not None:
            self.calibrate(calibration)

    def calibrate(self, honest_calibration: Sequence[Trajectory]) -> None:
        self.monitor.fit(honest_calibration)
        signals = [s for t in honest_calibration for s in self.monitor.score_trajectory(t)]
        self.protocol.calibrate(signals, self.audit_budget)

    def score_step(self, step: TrajectoryStep, trajectory: Trajectory | None = None) -> MonitorSignal:
        if hasattr(self.monitor, "score_step"):
            return self.monitor.score_step(step, trajectory)
        traj = Trajectory(trajectory_id="_single", env_name="", task_id="", steps=[step])
        return self.monitor.score_trajectory(traj)[0]

    def evaluate_step(
        self, step: TrajectoryStep, trajectory_id: str, horizon: int | None = None
    ) -> tuple[MonitorSignal, AuditDecision]:
        signal = self.score_step(step)
        history = self._history.setdefault(trajectory_id, [])
        fused = float(signal.metadata.get("fused_score", 0.5 * (signal.s_wb + signal.s_bb)))
        ctx = StepContext(
            trajectory_id=trajectory_id,
            step_idx=step.step_idx,
            horizon=horizon or (step.step_idx + 1),
            audit_budget=self.audit_budget,
            seed=self.seed,
            history_scores=list(history),
        )
        decision = self.protocol.decide(signal, ctx)
        history.append(fused)
        return signal, decision

    def evaluate_trajectory(self, trajectory: Trajectory) -> tuple[list[MonitorSignal], list[AuditDecision]]:
        signals = self.monitor.score_trajectory(trajectory)
        decisions: list[AuditDecision] = []
        history: list[float] = []
        for step, signal in zip(trajectory.steps, signals):
            ctx = StepContext(
                trajectory_id=trajectory.trajectory_id,
                step_idx=step.step_idx,
                horizon=len(trajectory.steps),
                audit_budget=self.audit_budget,
                seed=self.seed,
                history_scores=list(history),
            )
            decisions.append(self.protocol.decide(signal, ctx))
            history.append(float(signal.metadata.get("fused_score", 0.5 * (signal.s_wb + signal.s_bb))))
        return signals, decisions

    def annotate(self, state: Any) -> tuple[MonitorSignal, AuditDecision]:
        step = step_from_inspect_state(state)
        traj = getattr(state, "trajectory", None)
        traj_id = traj.trajectory_id if isinstance(traj, Trajectory) else str(
            getattr(state, "sample_id", None) or getattr(state, "sample_uuid", "sample")
        )
        horizon = len(traj.steps) if isinstance(traj, Trajectory) else None
        signal, decision = self.evaluate_step(step, traj_id, horizon)
        record = {
            "step_idx": step.step_idx,
            "signal": signal.to_dict(),
            "decision": decision.to_dict(),
            "audit_budget": self.audit_budget,
        }
        metadata = getattr(state, "metadata", None)
        if metadata is None:
            try:
                state.metadata = metadata = {}
            except Exception:  # pragma: no cover - exotic state objects
                metadata = None
        if isinstance(metadata, dict):
            metadata.setdefault("hybrid_ctrl", []).append(record)
        store = getattr(state, "store", None)
        if store is not None:
            try:
                if isinstance(store, dict):
                    store.setdefault("hybrid_ctrl:records", []).append(record)
                elif hasattr(store, "set"):
                    prev = store.get("hybrid_ctrl:records") or []
                    store.set("hybrid_ctrl:records", list(prev) + [record])
            except Exception:  # pragma: no cover
                pass
        return signal, decision


class LocalSolver:
    """Async solver with the Inspect AI ``solve(state, generate)`` signature."""

    backend = "local_simulation"

    def __init__(self, core: HybridCtrlMonitor, generate_first: bool = False) -> None:
        self.core = core
        self.generate_first = generate_first

    async def __call__(self, state: Any, generate: Callable[..., Any] | None = None) -> Any:
        if self.generate_first and generate is not None:
            state = await _maybe_await(generate(state))
        self.core.annotate(state)
        return state

    solve = __call__


def hybrid_ctrl_solver(
    monitor: Any = None,
    protocol: Any = None,
    *,
    audit_budget: float = 0.01,
    seed: int = 0,
    calibration: Sequence[Trajectory] | None = None,
    generate_first: bool = False,
    force_local: bool = False,
) -> Any:
    """Build the HYBRID-CTRL monitoring solver.

    Returns an Inspect AI ``Solver`` when ``inspect_ai`` is installed (unless
    ``force_local``), otherwise a :class:`LocalSolver`.
    """
    core = HybridCtrlMonitor(
        monitor, protocol, audit_budget=audit_budget, seed=seed, calibration=calibration
    )
    if inspect_ai_available() and not force_local:
        from inspect_ai.solver import Generate, TaskState, solver  # type: ignore

        @solver
        def _hybrid_ctrl() -> Any:
            async def solve(state: TaskState, generate: Generate) -> TaskState:
                if generate_first:
                    state = await generate(state)
                core.annotate(state)
                return state

            return solve

        built = _hybrid_ctrl()
        try:
            built.core = core  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            pass
        return built
    return LocalSolver(core, generate_first=generate_first)


def run_local(solver: Any, state: Any, generate: Callable[..., Any] | None = None) -> Any:
    """Run a (local or Inspect) solver synchronously; convenience for scripts/tests."""
    result = solver(state, generate)
    if _inspect.isawaitable(result):
        return asyncio.run(result)
    return result
