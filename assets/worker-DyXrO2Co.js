var e=`"""Lab cell agent: simulated plate workcell with a planner, validator, and executor."""

__version__ = "0.1.0"
`,t=`"""Action registry: preconditions and effects are declared once here (WLD-03).

validator.py (dry run) and executor.py (live re-check) both call ACTIONS[...].check / .apply,
so those two cannot disagree about the rules. The simulator is different: it is "reality" and
enforces its own rules in its own code. tests/contract/test_validator_agrees_with_sim.py checks
that every short plan the validator accepts also runs on FakeSim.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

from labcell.issues import ErrorCode, Issue
from labcell.plan import Move, Step
from labcell.world import World, WorldConfig, parse_slot


class ParamRange(NamedTuple):
    low: float
    high: float
    unit: str


@dataclass(frozen=True)
class ActionSpec:
    name: str
    check: Callable[[World, Step], list[Issue]]
    apply: Callable[[World, Step], None]
    allowed_station_kinds: frozenset[str] | None = None
    param_ranges: Mapping[str, ParamRange] = field(default_factory=lambda: MappingProxyType({}))


def _check_move(world: World, step: Move) -> list[Issue]:
    issues: list[Issue] = []
    actual = world.location(step.labware_id)
    if actual != step.source:
        issues.append(
            Issue(
                code=ErrorCode.PLATE_NOT_AT_SOURCE,
                step_id=step.step_id,
                message=(
                    f"step {step.step_id} moves {step.labware_id} from {step.source}, "
                    f"but {step.labware_id} is at {actual} at that point"
                ),
            )
        )
    other = world.occupant(step.destination)
    if other == step.labware_id:
        # A no-op move (source == destination). The simulator refuses it, so the dry run must too.
        issues.append(
            Issue(
                code=ErrorCode.SLOT_OCCUPIED,
                step_id=step.step_id,
                message=(
                    f"step {step.step_id} moves {step.labware_id} into {step.destination}, "
                    f"the slot it is already in"
                ),
            )
        )
    elif other is not None:
        issues.append(
            Issue(
                code=ErrorCode.SLOT_OCCUPIED,
                step_id=step.step_id,
                message=(
                    f"step {step.step_id} puts {step.labware_id} into {step.destination}, "
                    f"which already holds {other}"
                ),
            )
        )
    return issues


def _apply_move(world: World, step: Move) -> None:
    world.move_plate(step.labware_id, step.destination)


def _check_in_place(world: World, step: Step) -> list[Issue]:
    actual = world.location(step.labware_id)
    if actual == step.source:
        return []
    verb = "dispenses into" if step.action == "dispense" else f"{step.action}s"
    return [
        Issue(
            code=ErrorCode.PLATE_NOT_AT_SOURCE,
            step_id=step.step_id,
            message=(
                f"step {step.step_id} {verb} {step.labware_id} at {step.source}, "
                f"but {step.labware_id} is at {actual} at that point"
            ),
        )
    ]


def _apply_in_place(world: World, step: Step) -> None:
    """In-place actions have no occupancy effect in Phase 1: the plate stays where it is."""


MOVE = ActionSpec(name="move", check=_check_move, apply=_apply_move)

# Station rules and parameter ranges are declared here and nowhere else (D-12).
DISPENSE = ActionSpec(
    "dispense",
    _check_in_place,
    _apply_in_place,
    frozenset({"liquid_handler"}),
    {"volume_ul": ParamRange(1, 300, "µL")},
)
INCUBATE = ActionSpec(
    "incubate",
    _check_in_place,
    _apply_in_place,
    frozenset({"incubator"}),
    {"temperature_c": ParamRange(30, 45, "°C"), "duration_min": ParamRange(1, 120, "min")},
)
READ = ActionSpec(
    "read",
    _check_in_place,
    _apply_in_place,
    frozenset({"plate_reader"}),
    {"wavelength_nm": ParamRange(230, 1000, "nm")},
)

# The planner's default parameters live next to the ranges they must satisfy.
DEFAULT_PARAMS: dict[str, dict[str, float]] = {
    "dispense": {"volume_ul": 50},
    "incubate": {"temperature_c": 37, "duration_min": 30},
    "read": {"wavelength_nm": 450},
}

ACTIONS: dict[str, ActionSpec] = {
    "move": MOVE,
    "dispense": DISPENSE,
    "incubate": INCUBATE,
    "read": READ,
}


def _station_kind(cfg: WorldConfig, slot: str) -> str | None:
    try:
        station = cfg.station(parse_slot(slot).station)
    except ValueError:
        return None
    return station.kind if station is not None else None


def check_safety(cfg: WorldConfig, step: Step) -> list[Issue]:
    """Station-kind and parameter-range rules for one step.

    The validator's safety layer and the executor's per-step re-check both call this, so a plan
    that skipped validation still cannot run an action at the wrong station or out of range.
    """
    spec = ACTIONS[step.action]
    issues: list[Issue] = []
    if spec.allowed_station_kinds is not None:
        kind = _station_kind(cfg, step.source)
        if kind not in spec.allowed_station_kinds:
            allowed = ", ".join(sorted(spec.allowed_station_kinds))
            issues.append(
                Issue(
                    code=ErrorCode.WRONG_STATION,
                    step_id=step.step_id,
                    message=(
                        f"step {step.step_id}: {step.action} cannot run at {step.source} "
                        f"({kind or 'unknown station'}); allowed: {allowed}"
                    ),
                )
            )
    for name, rng in spec.param_ranges.items():
        value = getattr(step.params, name)
        if not rng.low <= value <= rng.high:
            issues.append(
                Issue(
                    code=ErrorCode.PARAM_OUT_OF_RANGE,
                    step_id=step.step_id,
                    message=(
                        f"step {step.step_id}: {step.action} {name} is {value} {rng.unit}; "
                        f"allowed {rng.low}–{rng.high} {rng.unit}"
                    ),
                )
            )
    return issues
`,n=`"""Shared Pydantic base: strict (no unknown keys) and immutable."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
`,r=`"""Entry point for the static web version: one request in, the run's events out as JSON.

Runs under Pyodide in a Web Worker (see web/src/worker.ts), and equally under normal Python. It
uses the same run_cell as the CLI, with the offline planner and FakeSim. There is no physics here:
the page animates the returned events. Timestamps are left out so the same request always returns
the same text.
"""

from __future__ import annotations

import io
import json
from functools import cache

import yaml
from rich.console import Console

from labcell.cell import run_cell
from labcell.events import EventBus, EventType
from labcell.faults import KINDS, ArmedFaults, FaultOptions, parse_fault_flags
from labcell.planners.rule_based import RuleBasedPlanner
from labcell.world import DEFAULT_WORLD_PATH, WorldConfig

MAX_REQUEST_LENGTH = 300


@cache
def _world() -> WorldConfig:
    return WorldConfig.model_validate(
        yaml.safe_load(DEFAULT_WORLD_PATH.read_text(encoding="utf-8"))
    )


def run_request(request: str, unsafe: str | None = None, trouble: str = "") -> str:
    """Run one request and return a JSON list of {type, payload}, ending with run_finished.

    \`unsafe="random"\` makes the planner plant one mistake for the safety check to catch.
    \`trouble\` breaks things for real (in the simulated lab): a comma-separated list of kinds, each
    either \`drop\` (the first step it can apply to) or \`drop@3\` (that step). The same input always
    gives the same events, so the page can add trouble mid-run: it asks again with one more item
    and carries on from the step where the two runs part.
    """
    items = [item for item in trouble.split(",") if item]
    armed = ArmedFaults()
    for item in items:
        if "@" not in item:
            if item not in KINDS:
                raise ValueError(f"unknown trouble: {item}")
            armed.arm(item)  # type: ignore[arg-type]
    specs = parse_fault_flags([item for item in items if "@" in item])
    bus = EventBus("browser")
    result = run_cell(
        request=request[:MAX_REQUEST_LENGTH],
        world_config=_world(),
        bus=bus,
        console=Console(file=io.StringIO(), width=120),
        planner=RuleBasedPlanner(unsafe),
        fault_options=FaultOptions(specs=specs, armed=armed),
    )
    bus.publish(EventType.RUN_FINISHED, {"status": result.status, "exit_code": result.exit_code})
    return json.dumps([{"type": str(e.type), "payload": e.payload} for e in bus.events])
`,i=`"""The run core: plan (or load), validate, execute, with no log file and no run id.

\`run_pipeline\` wraps this with a run log and a console renderer for \`labcell run\`; the metrics
runner calls it directly with a quiet console and an in-memory bus. PyBullet is never imported
here: simulators come from \`sim\` or \`make_sim\`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from rich.console import Console
from rich.text import Text

from labcell.events import Event, EventBus, EventType
from labcell.executor import ExecutionError, run_plan
from labcell.exitcodes import ESCALATION_EXIT_CODE, EXIT_CODES, RunStatus
from labcell.faults import FaultInjector, FaultOptions, InjectionRecord
from labcell.issues import ErrorCode
from labcell.planners.base import Planner, PlannerUnavailable, PlanningRefused
from labcell.planners.pricing import estimate_cost_usd
from labcell.planners.rule_based import EXAMPLE_REQUESTS, RuleBasedPlanner
from labcell.recovery import CHECK_TEXT, Escalated, Recoverer
from labcell.render import (
    render_attempts,
    render_issues,
    render_nothing_moved,
    render_plan,
    render_planner_unavailable,
    render_refusal,
    render_request,
    render_usage_line,
    render_validation,
)
from labcell.repair import MAX_PLAN_ATTEMPTS, RepairOutcome, plan_with_repair
from labcell.sim.base import FaultInjectable, PhaseSink, SimBackend, SimError
from labcell.sim.fake import FakeSim
from labcell.validator import ValidationResult, validate
from labcell.world import World, WorldConfig

__all__ = ["ESCALATION_EXIT_CODE", "EXIT_CODES", "CellResult", "RunStatus", "run_cell"]


@dataclass
class CellResult:
    status: str
    exit_code: int
    belief: World | None
    injections: list[InjectionRecord] = field(default_factory=list)
    integrity_flags: list[str] = field(default_factory=list)


class _StepTracker:
    """Bus subscriber that remembers the step now executing, so phase events can carry it."""

    def __init__(self) -> None:
        self.step_id: int | None = None

    def __call__(self, event: Event) -> None:
        if event.type == EventType.STEP_STARTED:
            self.step_id = event.payload["step_id"]


class _IntegrityCollector:
    """Bus subscriber that remembers plates a recovery flagged for a sample-integrity check."""

    def __init__(self) -> None:
        self.plates: list[str] = []
        self._step_plate: dict[int, str] = {}

    def __call__(self, event: Event) -> None:
        if event.type == EventType.STEP_STARTED:
            self._step_plate[event.payload["step_id"]] = event.payload["labware_id"]
        elif event.type == EventType.RECOVERY_RESULT and event.payload.get(
            "sample_integrity_check"
        ):
            plate = self._step_plate.get(event.payload["step_id"])
            if plate is not None and plate not in self.plates:
                self.plates.append(plate)


def run_cell(
    *,
    request: str | None = None,
    plan_text: str | bytes | None = None,
    plan_label: str | None = None,
    world_config: WorldConfig,
    bus: EventBus,
    console: Console,
    sim: SimBackend | None = None,
    make_sim: Callable[[PhaseSink], SimBackend] | None = None,
    phase_sink: PhaseSink | None = None,
    planner: Planner | None = None,
    step_delay: float = 0.0,
    fault_options: FaultOptions | None = None,
) -> CellResult:
    """Run one request (or plan) through the cell, publishing every event on \`bus\`."""
    if (request is None) == (plan_text is None):
        raise ValueError("give exactly one of request or plan_text")
    tracker = _StepTracker()
    bus.subscribe(tracker)
    integrity = _IntegrityCollector()
    bus.subscribe(integrity)
    belief = World.from_config(world_config)
    if phase_sink is None:

        def phase_sink(phase: str, info: dict[str, Any]) -> None:
            bus.publish(
                EventType.MOTION_PHASE, {"step_id": tracker.step_id, "phase": phase, **info}
            )

    injections: list[InjectionRecord] = []
    status, exit_code = _run_stages(
        request,
        plan_text,
        plan_label,
        world_config,
        bus,
        console,
        sim,
        make_sim,
        phase_sink,
        planner,
        step_delay,
        belief,
        fault_options,
        injections,
    )
    return CellResult(status, exit_code, belief, injections, list(integrity.plates))


def _run_stages(
    request: str | None,
    plan_text: str | bytes | None,
    plan_label: str | None,
    world_config: WorldConfig,
    bus: EventBus,
    console: Console,
    sim: SimBackend | None,
    make_sim: Callable[[PhaseSink], SimBackend] | None,
    phase_sink: PhaseSink,
    planner: Planner | None,
    step_delay: float,
    belief: World,
    fault_options: FaultOptions | None,
    injections: list[InjectionRecord],
) -> tuple[RunStatus, int]:
    """Plan (or load), validate, execute. Returns the run status and the exit code."""

    if plan_text is not None:
        label = plan_label or "plan file"
        bus.publish(EventType.RUN_STARTED, {"mode": "plan_file", "source": label})
        size = len(plan_text) if isinstance(plan_text, bytes) else len(plan_text.encode("utf-8"))
        bus.publish(EventType.PLAN_LOADED, {"source": label, "bytes": size})
        result = validate(plan_text, world_config, belief)
        return _validate_and_execute(
            result,
            f"Plan (from {label})",
            bus,
            console,
            sim,
            make_sim,
            phase_sink,
            world_config,
            belief,
            step_delay,
            fault_options=fault_options,
            injections=injections,
        )

    assert request is not None
    bus.publish(EventType.RUN_STARTED, {"mode": "request"})
    render_request(console, request)
    bus.publish(EventType.REQUEST_RECEIVED, {"text": request})
    planner = planner or RuleBasedPlanner()
    attach = getattr(planner, "attach_events", None)
    if callable(attach):
        attach(bus.publish)

    try:
        outcome = plan_with_repair(planner, request, belief, world_config, bus)
    except PlanningRefused as exc:
        _report_claude_usage(planner, bus, console)
        # The examples are rule-based phrasings; Claude does not need them (IN-03).
        examples = () if getattr(planner, "name", "") == "claude" else EXAMPLE_REQUESTS
        bus.publish(EventType.PLANNER_REFUSED, {"reason": exc.reason, "examples": list(examples)})
        render_refusal(console, exc.reason, examples)
        return "refused", EXIT_CODES["refused"]
    except PlannerUnavailable as exc:
        _report_claude_usage(planner, bus, console)
        bus.publish(
            EventType.PLANNER_UNAVAILABLE,
            {
                "kind": exc.kind,
                "message": exc.message,
                "status_code": exc.status_code,
                "model": getattr(planner, "model", None),
            },
        )
        render_planner_unavailable(console, exc.message)
        render_nothing_moved(console)
        return "planner_unavailable", EXIT_CODES["planner_unavailable"]

    rejected_once = len(outcome.attempts) > 1 or not outcome.attempts[0].accepted
    # Claude's one-line summary (display only); the offline planner has none. On the accepted
    # path it belongs to the accepted submission (D-17).
    summary = getattr(planner, "summary", None)
    if rejected_once:
        render_attempts(
            console,
            outcome,
            summary=summary,
            recipient="Claude" if planner.name == "claude" else "planner",
        )
    if outcome.status == "accepted":
        assert outcome.result is not None
        try:
            return _validate_and_execute(
                outcome.result,
                _plan_title(planner),
                bus,
                console,
                sim,
                make_sim,
                phase_sink,
                world_config,
                belief,
                step_delay,
                show_plan=not rejected_once,
                fault_options=fault_options,
                injections=injections,
                planner=planner,
                request=request,
                summary=summary,
            )
        finally:
            # Reported after execution so a recovery replan's API call is in the total (WR-02).
            _report_claude_usage(planner, bus, console)
    _report_claude_usage(planner, bus, console)
    return _escalate(outcome, bus, console, belief)


def _report_claude_usage(planner: Planner, bus: EventBus, console: Console) -> None:
    """Log and print what Claude spent. Silent for planners that made no API call (D-18)."""
    usage = getattr(planner, "usage", None)
    if usage is None or usage.calls <= 0:
        return
    model = getattr(planner, "model", "")
    bus.publish(
        EventType.CLAUDE_USAGE,
        {"model": model, **usage.as_dict(), "cost_usd": estimate_cost_usd(model, usage)},
    )
    render_usage_line(console, model, usage)


def _plan_title(planner: Planner) -> str:
    return getattr(planner, "plan_title", "Plan (rule-based offline planner)")


def _escalate(
    outcome: RepairOutcome, bus: EventBus, console: Console, belief: World
) -> tuple[RunStatus, int]:
    """The planner never produced a safe plan: say nothing moved and refuse. No simulator.

    The reason says which way it ended (WR-04): every attempt used ("exhausted"), or the planner
    refused to repair a rejected plan before then ("refused"). Both exit 3: no safe plan exists
    and a human has to look at the request.
    """
    last = outcome.attempts[-1]
    reason = (
        ErrorCode.PLANNER_GAVE_UP
        if outcome.status == "refused"
        else ErrorCode.PLAN_ATTEMPTS_EXHAUSTED
    )
    bus.publish(
        EventType.VALIDATION_FAILED,
        {
            "layers": [layer.model_dump() for layer in outcome.result.layers]
            if outcome.result
            else [],
            "issues": [i.model_dump() for i in last.issues],
        },
    )
    render_nothing_moved(console)
    tried = []
    for rec in outcome.attempts:
        found = ", ".join(
            f"{i.code} at step {i.step_id}" if i.step_id is not None else str(i.code)
            for i in rec.issues
        )
        tried.append(f"attempt {rec.attempt}/{MAX_PLAN_ATTEMPTS}: rejected {found}")
    if outcome.refusal_reason:
        tried.append(f"planner gave up: {outcome.refusal_reason}")
    bus.publish(
        EventType.ESCALATED,
        {
            "reason": str(reason),
            "step_id": None,
            "plate_id": next(
                (r.plan.steps[0].labware_id for r in reversed(outcome.attempts) if r.plan), None
            ),
            "tried": tried,
            "plates": {p.id: belief.location(p.id) for p in belief.config.plates},
            "check": CHECK_TEXT[reason],
            "exit_code": ESCALATION_EXIT_CODE,
        },
    )
    return "escalated", ESCALATION_EXIT_CODE


def _validate_and_execute(
    result: ValidationResult,
    title: str,
    bus: EventBus,
    console: Console,
    sim: SimBackend | None,
    make_sim: Callable[[PhaseSink], SimBackend] | None,
    phase_sink: PhaseSink,
    world_config: WorldConfig,
    belief: World,
    step_delay: float,
    show_plan: bool = True,
    fault_options: FaultOptions | None = None,
    planner: Planner | None = None,
    request: str | None = None,
    injections: list[InjectionRecord] | None = None,
    summary: str | None = None,
) -> tuple[RunStatus, int]:
    """Shared tail: show the plan, show validation, then either reject or execute.

    A rejected result returns before the executor or simulator is ever touched.
    """
    if not show_plan:
        pass  # the repair attempts already printed this plan
    elif result.plan is not None:
        render_plan(console, result.plan, title, failing=result.failing_step_ids(), summary=summary)
    else:
        console.print(Text("Plan could not be read", style="red"))
    bus.publish(
        EventType.VALIDATION_PASSED if result.ok else EventType.VALIDATION_FAILED,
        {
            "layers": [layer.model_dump() for layer in result.layers],
            "issues": [i.model_dump() for i in result.issues],
        },
    )
    render_validation(console, result)
    if not result.ok:
        render_issues(console, result.issues)
        return "rejected", EXIT_CODES["rejected"]

    # A sim the caller passed in is the caller's to close; one built here is ours.
    owned = sim is None and make_sim is not None
    try:
        if sim is None:
            sim = make_sim(phase_sink) if make_sim is not None else FakeSim()
        sim.load(world_config)
    except SimError as exc:
        console.print(Text(f"simulator could not start: {exc}"), soft_wrap=True)
        _close_if_owned(sim, owned)
        return "sim_unavailable", EXIT_CODES["sim_unavailable"]
    before_step = None
    if fault_options is not None:
        injector = FaultInjector(cast(FaultInjectable, sim), world_config, fault_options)

        def log_injection(record: InjectionRecord) -> None:
            if injections is not None:
                injections.append(record)
            # Ground truth goes to the log for honesty; the monitor never reads the bus.
            # An injection that could not apply is still logged, with applied false.
            bus.publish(EventType.FAULT_INJECTED, record.model_dump())

        assert result.plan is not None  # only an accepted plan reaches this point
        for record in injector.unmatched(result.plan):  # --fault for a step the plan lacks
            log_injection(record)

        def before_step(step: Any) -> None:
            record = injector.before_step(step)
            if record is not None:
                log_injection(record)

    recoverer = Recoverer(
        sim=sim, world_config=world_config, bus=bus, planner=planner, request=request
    )
    try:
        run_plan(
            result,
            belief,
            sim,
            bus,
            step_delay=step_delay,
            before_step=before_step,
            recoverer=recoverer,
        )
    except Escalated:
        return "escalated", EXIT_CODES["escalated"]
    except ExecutionError:
        return "failed", EXIT_CODES["failed"]
    finally:
        _close_if_owned(sim, owned)
    return "completed", EXIT_CODES["completed"]


def _close_if_owned(sim: SimBackend | None, owned: bool) -> None:
    close = getattr(sim, "close", None)
    if owned and close is not None:
        close()
`,a=`# Slots are addressed as "<station_id>/<slot_number>", numbered from 1 (for example hotel/3).
# Every plate starts at its \`home\` slot; the planner returns plates there at the end of a run.
#
# layout: 3D placement used only by PyBulletSim (FakeSim ignores it). Stations are stylized
# colored blocks, not device models. Angles run left to right in workflow order.
#   angle_deg / radius_m: polar position around the arm base (0 deg = straight ahead)
#   size_m: block size (radial, tangential, height) in meters
#   slot_offsets_m: one (radial, tangential) offset per slot, from the block center
#   label_side: where the station name sits in the dashboard camera view (default below).
#     The outer stations point outward and the inner ones down, into open floor, so no leader
#     line crosses another block or the gripper while it works at a station.
stations:
  - id: hotel
    kind: plate_hotel
    slots: 4
    layout:
      angle_deg: -60
      radius_m: 0.55
      size_m: [0.34, 0.30, 0.04]
      color: [0.6, 0.6, 0.7]
      slot_offsets_m: [[-0.08, -0.065], [-0.08, 0.065], [0.08, -0.065], [0.08, 0.065]]
      label_side: left
  - id: liquid_handler
    kind: liquid_handler
    slots: 1
    layout:
      angle_deg: -20
      radius_m: 0.55
      size_m: [0.18, 0.14, 0.04]
      color: [0.9, 0.6, 0.2]
      slot_offsets_m: [[0, 0]]
  - id: incubator
    kind: incubator
    slots: 2
    layout:
      angle_deg: 20
      radius_m: 0.55
      size_m: [0.18, 0.26, 0.04]
      color: [0.3, 0.7, 0.4]
      slot_offsets_m: [[0, -0.06], [0, 0.06]]
  - id: plate_reader
    kind: plate_reader
    slots: 1
    layout:
      angle_deg: 60
      radius_m: 0.55
      size_m: [0.18, 0.14, 0.04]
      color: [0.7, 0.3, 0.6]
      slot_offsets_m: [[0, 0]]
      label_side: right
plates:
  - {id: P1, type: microplate_96, barcode: LC-0001, home: hotel/1}
  - {id: P2, type: microplate_96, barcode: LC-0002, home: hotel/2}
  - {id: P3, type: microplate_96, barcode: LC-0003, home: hotel/3}
  - {id: P4, type: microplate_96, barcode: LC-0004, home: hotel/4}
`,o=`"""Event bus and JSONL run log. Every observable thing in a run is an Event."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    REQUEST_RECEIVED = "request_received"
    PLAN_CREATED = "plan_created"
    PLAN_ATTEMPT = "plan_attempt"
    PLAN_LOADED = "plan_loaded"
    PLANNER_REFUSED = "planner_refused"
    PLANNER_UNAVAILABLE = "planner_unavailable"
    CLAUDE_EXCHANGE = "claude_exchange"
    CLAUDE_USAGE = "claude_usage"
    VALIDATION_PASSED = "validation_passed"
    VALIDATION_FAILED = "validation_failed"
    STEP_STARTED = "step_started"
    MOTION_PHASE = "motion_phase"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    FAULT_INJECTED = "fault_injected"
    FAULT_DETECTED = "fault_detected"
    RECOVERY_STARTED = "recovery_started"
    RECOVERY_RESULT = "recovery_result"
    WORLD_RESYNCED = "world_resynced"
    ESCALATED = "escalated"
    RUN_FINISHED = "run_finished"


class Event(BaseModel):
    run_id: str
    seq: int
    ts: datetime
    type: EventType
    payload: dict[str, Any]


def new_run_id(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(2)}"


def monotonic_utc_clock() -> Callable[[], datetime]:
    """A UTC clock that never goes backwards.

    Reads the wall clock once, then adds time.monotonic() deltas. Under WSL2 the
    wall clock is periodically stepped back to match Windows, which once made a
    run's timestamps jump back ~1.7 s mid-step.
    """
    wall0 = datetime.now(UTC)
    mono0 = time.monotonic()
    return lambda: wall0 + timedelta(seconds=time.monotonic() - mono0)


class EventBus:
    def __init__(self, run_id: str, clock: Callable[[], datetime] | None = None) -> None:
        self.run_id = run_id
        self._clock = clock or monotonic_utc_clock()
        self._handlers: list[Callable[[Event], None]] = []
        self.events: list[Event] = []

    def subscribe(self, handler: Callable[[Event], None]) -> None:
        self._handlers.append(handler)

    def publish(self, type: EventType, payload: dict[str, Any] | None = None) -> Event:
        event = Event(
            run_id=self.run_id,
            seq=len(self.events) + 1,
            ts=self._clock(),
            type=type,
            payload=payload or {},
        )
        self.events.append(event)
        for handler in self._handlers:
            handler(event)
        return event


class RunLog:
    """Appends one JSON line per event and flushes, so a crash still leaves a usable log."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = self.path.open("a", encoding="utf-8")

    def __call__(self, event: Event) -> None:
        if self._fh is None:
            raise ValueError("run log is closed")
        self._fh.write(event.model_dump_json() + "\\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
`,s=`"""Executor: runs a validated plan step by step against a SimBackend.

It trusts nothing it was not told: it refuses unvalidated plans, re-checks each step's
preconditions (against its belief state) and safety rules through the shared ACTIONS registry,
and also checks what the sim reports.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from labcell.actions import ACTIONS, check_safety
from labcell.events import EventBus, EventType
from labcell.issues import ErrorCode, Issue
from labcell.monitor import check_after_failed_carry, check_after_transfer, check_before_step
from labcell.plan import Plan, Step
from labcell.recovery import Decision, Recoverer
from labcell.sim.base import SimBackend, SimError
from labcell.validator import ValidationResult
from labcell.world import World


class PlanNotValidated(Exception):
    """run_plan was given a plan that did not pass validation."""


class ExecutionError(Exception):
    """A step failed at run time."""


def _payload(step: Step) -> dict[str, Any]:
    params = getattr(step, "params", None)
    return {
        "step_id": step.step_id,
        "action": step.action,
        "labware_id": step.labware_id,
        "source": step.source,
        "destination": getattr(step, "destination", None),
        "params": params.model_dump() if params is not None else None,
    }


def _actuate(sim: SimBackend, step: Step) -> None:
    if step.action == "move":
        sim.transfer(step.labware_id, step.source, step.destination)
    else:
        sim.run_operation(step.action, step.labware_id, step.source, step.params.model_dump())


MAX_CHECK_ROUNDS = 10  # belt and braces: the Recoverer bounds its own attempts too


def _clear_faults(
    step: Step,
    belief: World,
    sim: SimBackend,
    bus: EventBus,
    recoverer: Recoverer | None,
    plan: Plan | None,
    completed_ids: list[int],
) -> tuple[bool, Decision | None]:
    """Check sensors before a step; hand any fault to the recoverer.

    Returns (a fault was handled, the Decision when it is a replan that the caller must apply).
    """
    handled = False
    for _ in range(MAX_CHECK_ROUNDS):
        fault = check_before_step(sim, belief, step)
        if fault is None:
            return handled, None
        bus.publish(EventType.FAULT_DETECTED, fault.model_dump(mode="json"))
        if recoverer is None:  # fail closed: no recovery configured
            message = f"step {step.step_id}: {fault.observed} (expected {fault.expected})"
            issue = Issue(code=fault.code, step_id=step.step_id, message=message)
            bus.publish(
                EventType.STEP_FAILED,
                {"step_id": step.step_id, "issues": [issue.model_dump()]},
            )
            raise ExecutionError(message)
        decision = recoverer.handle(fault, step, belief, plan, completed_ids)
        handled = True
        if decision.kind == "replan":
            return handled, decision
    assert recoverer is not None and fault is not None
    raise recoverer.escalate(
        fault, tried=[f"fault still present after {MAX_CHECK_ROUNDS} checks"], belief=belief
    )


def run_plan(
    result: ValidationResult,
    belief: World,
    sim: SimBackend,
    bus: EventBus,
    *,
    step_delay: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    before_step: Callable[[Step], None] | None = None,
    recoverer: Recoverer | None = None,
) -> World:
    if not result.ok or result.plan is None:
        raise PlanNotValidated("refusing to execute a plan that did not pass validation")
    steps = list(result.plan.steps)  # a later replan replaces the tail of this list
    completed_ids: list[int] = []
    recovered_ids: set[int] = set()  # steps that needed recovery, even across a replan restart
    index = 0
    while index < len(steps):
        step = steps[index]
        index += 1
        payload = _payload(step)
        bus.publish(EventType.STEP_STARTED, payload)
        if before_step is not None:
            before_step(step)
        handled, decision = _clear_faults(
            step, belief, sim, bus, recoverer, Plan(steps=list(steps)), completed_ids
        )
        if handled:
            recovered_ids.add(step.step_id)
        if decision is not None and decision.kind == "replan":
            assert decision.result is not None and decision.result.plan is not None
            # The validated recovery plan replaces this step and everything after it.
            steps[index - 1 :] = decision.result.plan.steps
            index -= 1
            continue
        issues: list[Issue] = ACTIONS[step.action].check(belief, step)
        issues += check_safety(belief.config, step)
        if sim.plate_slot(step.labware_id) != step.source:
            issues.append(
                Issue(
                    code=ErrorCode.PLATE_NOT_AT_SOURCE,
                    step_id=step.step_id,
                    message=(
                        f"step {step.step_id}: sensed {step.labware_id} at "
                        f"{sim.plate_slot(step.labware_id)}, not {step.source}"
                    ),
                )
            )
        if issues:
            bus.publish(
                EventType.STEP_FAILED,
                {"step_id": step.step_id, "issues": [i.model_dump() for i in issues]},
            )
            raise ExecutionError(issues[0].message)
        try:
            _actuate(sim, step)
        except SimError as exc:
            # A failed placement is read back from the sensors: where did the plate really end up?
            drop = check_after_transfer(sim, belief, step, exc) if recoverer is not None else None
            if drop is not None:
                assert recoverer is not None
                bus.publish(EventType.FAULT_DETECTED, drop.model_dump(mode="json"))
                after = recoverer.handle(drop, step, belief, Plan(steps=list(steps)), completed_ids)
                if after.kind == "replan":
                    assert after.result is not None and after.result.plan is not None
                    recovered_ids.add(step.step_id)
                    steps[index - 1 :] = after.result.plan.steps
                    index -= 1
                    continue
                if after.kind == "done":  # the recovery put the plate where the step wanted it
                    recovered_ids.add(step.step_id)  # belief was already resynced from sensors
                    completed_ids.append(step.step_id)
                    bus.publish(EventType.STEP_COMPLETED, {**payload, "status": "recovered"})
                    continue
            # Any other mid-carry failure can still leave the plate somewhere new (WR-03).
            # Nothing in the playbook fixes a failed arm, so freeze and report where it is.
            lost = check_after_failed_carry(sim, step, exc) if recoverer is not None else None
            if lost is not None:
                assert recoverer is not None
                bus.publish(EventType.FAULT_DETECTED, lost.model_dump(mode="json"))
                raise recoverer.escalate(
                    lost,
                    tried=[f"step {step.step_id} stopped mid-carry: {exc}; no automatic recovery"],
                    belief=belief,
                ) from exc
            sim_issues = (
                [Issue(code=exc.code, step_id=step.step_id, message=f"step {step.step_id}: {exc}")]
                if exc.code
                else []
            )
            bus.publish(
                EventType.STEP_FAILED,
                {
                    "step_id": step.step_id,
                    "issues": [i.model_dump() for i in sim_issues],
                    "error": str(exc),
                },
            )
            raise ExecutionError(sim_issues[0].message if sim_issues else str(exc)) from exc
        ACTIONS[step.action].apply(belief, step)
        completed_ids.append(step.step_id)
        bus.publish(
            EventType.STEP_COMPLETED,
            {**payload, "status": "recovered" if step.step_id in recovered_ids else "ok"},
        )
        if step_delay > 0:
            sleep(step_delay)
    return belief
`,c=`"""Run statuses and their process exit codes: the one table every module reads.

It imports nothing from labcell, so the cell, the recoverer, the pipeline and the renderer can all
use it without import cycles. The run log and the process exit code both come from here, so they
cannot disagree.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

RunStatus = Literal[
    "completed",
    "rejected",
    "refused",
    "failed",
    "sim_unavailable",
    "planner_unavailable",
    "escalated",
]

EXIT_CODES: Mapping[str, int] = MappingProxyType(
    {
        "completed": 0,
        "rejected": 1,
        "refused": 1,
        "failed": 1,
        "sim_unavailable": 2,
        # setup error: the Claude planner cannot be used (no key, or the API failed before
        # anything moved) (D-06, D-07)
        "planner_unavailable": 2,
        "escalated": 3,
    }
)
ESCALATION_EXIT_CODE = EXIT_CODES["escalated"]

# An unexpected exception is a bug, not a run status: Python exits 1 when it reaches the top.
# The run log's final event records the same code.
UNHANDLED_ERROR_EXIT_CODE = 1
`,l=`"""Fault injection: change reality (the simulator) behind the cell's back, on demand.

This is the only module that may use FaultInjectable. The monitor and recovery code detect
faults through ordinary sensors, so they would work unchanged if the injector were replaced by
a real broken instrument.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from labcell.base import StrictModel
from labcell.plan import MAX_STEPS, Plan, Step
from labcell.rng import RunRng
from labcell.sim.base import FaultInjectable
from labcell.world import WorldConfig, parse_slot

FaultKind = Literal["drop", "busy", "misplaced"]
# Fixed order: seeded draws in plan 03-07 index into it.
KINDS: tuple[str, ...] = ("drop", "busy", "misplaced")
MAX_FAULT_FLAGS = 10
BUSY_SECONDS_ON_DEMAND = 5.0
DROP_FRACTION = 0.4  # the gripper lets go this far through the carry (flat floor, not a block edge)

_FLAG_RE = re.compile(r"^(drop|busy|misplaced)@([1-9][0-9]?)$")


class FaultSpec(StrictModel):
    kind: FaultKind
    step_id: int
    seconds: float | None = None


def parse_fault_flag(text: str) -> FaultSpec:
    """Parse one \`kind@step\` flag. Raises ValueError for anything else."""
    match = _FLAG_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            f"fault flag must look like kind@step with kind one of {', '.join(KINDS)} "
            f"and step 1..{MAX_STEPS}, got {text!r}"
        )
    step_id = int(match.group(2))
    if step_id > MAX_STEPS:
        raise ValueError(f"fault step must be 1..{MAX_STEPS}, got {step_id}")
    return FaultSpec(kind=match.group(1), step_id=step_id)  # type: ignore[arg-type]


def parse_fault_flags(texts: list[str]) -> tuple[FaultSpec, ...]:
    if len(texts) > MAX_FAULT_FLAGS:
        raise ValueError(f"at most {MAX_FAULT_FLAGS} --fault flags, got {len(texts)}")
    specs = tuple(parse_fault_flag(t) for t in texts)
    steps = [s.step_id for s in specs]
    dupes = sorted({s for s in steps if steps.count(s) > 1})
    if dupes:
        raise ValueError(f"more than one fault for step {', '.join(map(str, dupes))}")
    return specs


class ArmedFaults:
    """Faults a person armed from the dashboard.

    Thread-safe: the web thread arms, the sim thread takes.

    An armed fault fires once, on the next step it can apply to. A step it cannot apply to (drop
    and misplaced need a move) leaves it armed.

    Callbacks run while the lock is held, so the snapshots reach the hub in the same order as the
    changes (arm on the web thread and take on the sim thread cannot publish out of order). They
    must be quick and must not call back into this object; RunHub.publish only takes its own short
    lock, so it cannot deadlock.
    """

    def __init__(self, on_change: Callable[[tuple[str, ...]], None] | None = None) -> None:
        self._lock = threading.Lock()
        self._kinds: list[str] = []
        self._on_change = on_change

    def _notify(self) -> None:
        # Caller holds self._lock (see the class docstring).
        if self._on_change is not None:
            self._on_change(tuple(self._kinds))

    def arm(self, kind: FaultKind) -> bool:
        """Arm a kind. Returns False when it was already armed (one entry per kind)."""
        with self._lock:
            if kind in self._kinds:
                return False
            self._kinds.append(kind)
            self._notify()
        return True

    def disarm(self, kind: FaultKind) -> bool:
        with self._lock:
            if kind not in self._kinds:
                return False
            self._kinds.remove(kind)
            self._notify()
        return True

    def snapshot(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._kinds)

    def announce(self) -> tuple[str, ...]:
        """Send the current snapshot through on_change if anything is armed; returns it.

        Under the lock, so it cannot interleave with a concurrent arm, disarm or take.
        """
        with self._lock:
            if self._kinds:
                self._notify()
            return tuple(self._kinds)

    def take(self, step: Step) -> FaultSpec | None:
        """Consume the first armed kind this step can take; None (nothing consumed) if none fits."""
        with self._lock:
            chosen = next(
                (k for k in self._kinds if k == "busy" or step.action == "move"),
                None,
            )
            if chosen is None:
                return None
            self._kinds.remove(chosen)
            self._notify()
        return FaultSpec(kind=chosen, step_id=step.step_id)  # type: ignore[arg-type]

    def clear(self, on_expired: Callable[[tuple[str, ...]], None] | None = None) -> tuple[str, ...]:
        """Disarm everything; returns the kinds that were still armed.

        on_change is not called. on_expired (if given) is called under the lock with the expired
        kinds when there were any, so its message cannot interleave with an arm or disarm.
        """
        with self._lock:
            expired = tuple(self._kinds)
            self._kinds.clear()
            if expired and on_expired is not None:
                on_expired(expired)
        return expired


@dataclass(frozen=True)
class FaultOptions:
    specs: tuple[FaultSpec, ...] = ()
    rate: float = 0.0
    rng: RunRng | None = None
    armed: ArmedFaults | None = None


class InjectionRecord(StrictModel):
    """Ground truth of what the injector did. The log keeps it; the monitor never reads it."""

    kind: str
    step_id: int
    plate_id: str
    station_id: str | None
    detail: str
    applied: bool


class FaultInjector:
    def __init__(self, sim: FaultInjectable, world_config: WorldConfig, options: FaultOptions):
        self._sim = sim
        self._cfg = world_config
        self._options = options
        self._armed_steps: set[int] = set()
        self._done: set[int] = set()  # one-shot per step (a retried step must not re-inject)
        self.records: list[InjectionRecord] = []

    def _scheduled_spec(self, step: Step) -> FaultSpec | None:
        """Seeded random faults at options.rate.

        Every draw comes from one generator keyed by the original step id, in a fixed order
        (trigger, kind, then busy seconds). The misplaced partner index is drawn later from a
        second generator with the same key, so the schedule never depends on the sim state.
        """
        rate = self._options.rate
        if rate <= 0.0 or self._options.rng is None:
            return None
        g = self._options.rng.draw("faults", step.step_id)
        if g.random() >= rate:
            return None
        kind = KINDS[int(g.integers(len(KINDS)))]
        if kind in ("drop", "misplaced") and step.action != "move":
            return None
        if kind == "busy":
            return FaultSpec(
                kind="busy", step_id=step.step_id, seconds=round(float(g.uniform(2.0, 14.0)), 1)
            )
        return FaultSpec(kind=kind, step_id=step.step_id)  # type: ignore[arg-type]

    def _partner_index(self, step: Step, count: int) -> int:
        """Seeded swap-partner choice: the draw after (trigger, kind) of the schedule generator.

        On-demand misplaced faults (and runs without a seed) keep "first candidate".
        """
        rng = self._options.rng
        if rng is None or self._options.rate <= 0.0 or self._on_demand(step):
            return 0
        g = rng.draw("faults", step.step_id)
        g.random()
        g.integers(len(KINDS))
        return int(g.integers(count))

    def _on_demand(self, step: Step) -> bool:
        return step.step_id in self._armed_steps or any(
            spec.step_id == step.step_id for spec in self._options.specs
        )

    def _spec_for(self, step: Step) -> FaultSpec | None:
        for spec in self._options.specs:
            if spec.step_id == step.step_id:
                return spec
        if self._options.armed is not None:
            spec = self._options.armed.take(step)
            if spec is not None:
                self._armed_steps.add(step.step_id)  # misplaced then picks the first candidate
                return spec
        return self._scheduled_spec(step)

    def unmatched(self, plan: Plan) -> list[InjectionRecord]:
        """On-demand specs for steps the plan does not have, as not-applied records (WR-06).

        Called once with the accepted plan, before execution, so \`--fault drop@9\` on a 3-step
        plan is reported instead of silently doing nothing. Those step ids are then closed, so a
        later replan that happens to reuse the id cannot inject after the run said it would not.
        """
        step_ids = {s.step_id for s in plan.steps}
        records = []
        for spec in self._options.specs:
            if spec.step_id in step_ids or spec.step_id in self._done:
                continue
            self._done.add(spec.step_id)
            record = InjectionRecord(
                kind=spec.kind,
                step_id=spec.step_id,
                plate_id="",
                station_id=None,
                detail=f"the plan has no step {spec.step_id}",
                applied=False,
            )
            self.records.append(record)
            records.append(record)
        return records

    def before_step(self, step: Step) -> InjectionRecord | None:
        if step.step_id in self._done:
            return None
        spec = self._spec_for(step)
        if spec is None:
            return None
        self._done.add(step.step_id)
        if spec.kind == "busy":
            return self._inject_busy(spec, step)
        if spec.kind == "misplaced":
            return self._inject_misplaced(spec, step)
        return self._inject_drop(spec, step)

    def _inject_drop(self, spec: FaultSpec, step: Step) -> InjectionRecord:
        """The gripper lets go of the plate part-way through the carry; physics does the rest."""
        if step.action != "move":
            detail, applied = f"step {step.step_id} is not a move", False
        else:
            self._sim.arm_drop(step.labware_id, DROP_FRACTION)
            detail, applied = f"grip released at {DROP_FRACTION:.0%} of the carry", True
        record = InjectionRecord(
            kind="drop",
            step_id=step.step_id,
            plate_id=step.labware_id,
            station_id=None,
            detail=detail,
            applied=applied,
        )
        self.records.append(record)
        return record

    def _inject_misplaced(self, spec: FaultSpec, step: Step) -> InjectionRecord:
        """A person swaps the step's plate with another plate. Partner choice is seeded."""
        partner: str | None = None
        partner_slot: str | None = None
        if step.action == "move":
            candidates: list[tuple[str, str]] = []
            for plate in sorted(p.id for p in self._cfg.plates if p.id != step.labware_id):
                slot = self._sim.plate_slot(plate)
                if slot is not None:
                    candidates.append((plate, slot))
            if candidates:
                partner, partner_slot = candidates[self._partner_index(step, len(candidates))]
        if step.action != "move":
            detail, applied = "misplaced applies only to moves", False
        elif partner is None or partner_slot is None:
            detail, applied = "no other plate to swap with", False
        else:
            self._sim.swap_plates(step.source, partner_slot)
            detail = f"swapped {step.labware_id} ({step.source}) with {partner} ({partner_slot})"
            applied = True
        record = InjectionRecord(
            kind="misplaced",
            step_id=step.step_id,
            plate_id=step.labware_id,
            station_id=None,
            detail=detail,
            applied=applied,
        )
        self.records.append(record)
        return record

    def _inject_busy(self, spec: FaultSpec, step: Step) -> InjectionRecord:
        slot = getattr(step, "destination", None) or step.source
        station = parse_slot(slot).station
        seconds = spec.seconds if spec.seconds is not None else BUSY_SECONDS_ON_DEMAND
        self._sim.set_station_busy(station, seconds)
        record = InjectionRecord(
            kind="busy",
            step_id=step.step_id,
            plate_id=step.labware_id,
            station_id=station,
            detail=f"{station} busy for {seconds:.1f} s",
            applied=True,
        )
        self.records.append(record)
        return record
`,u=`"""Run history: load JSONL run logs into a small relational database (SQLite).

The logs stay the source of truth. The database is built from them, so it can be deleted and
rebuilt at any time, and loading the same run twice replaces it instead of duplicating it.

    runs 1--* plan_attempts 1--* plan_issues
    runs 1--* steps
    runs 1--* faults 1--* recoveries
"""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from labcell.events import Event, EventType
from labcell.metrics import CODE_BY_KIND, FIXED_EPOCH

TABLES: tuple[str, ...] = (
    "runs",
    "plan_attempts",
    "plan_issues",
    "steps",
    "faults",
    "recoveries",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    source         TEXT NOT NULL,     -- request, plan_file or metrics
    started_at     TEXT,              -- UTC; NULL for metrics runs, which have no real clock
    request        TEXT,              -- NULL for a run made from a plan file
    status         TEXT NOT NULL,     -- completed, escalated, rejected, refused, unfinished, ...
    exit_code      INTEGER,
    belief_matches INTEGER            -- 1 or 0; NULL when nobody compared belief to the simulator
);
CREATE TABLE IF NOT EXISTS plan_attempts (
    attempt_id INTEGER PRIMARY KEY,
    run_id     TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    attempt    INTEGER NOT NULL,
    accepted   INTEGER NOT NULL,      -- 1 or 0
    UNIQUE (run_id, attempt)
);
CREATE TABLE IF NOT EXISTS plan_issues (
    issue_id   INTEGER PRIMARY KEY,
    attempt_id INTEGER NOT NULL REFERENCES plan_attempts (attempt_id) ON DELETE CASCADE,
    code       TEXT NOT NULL,
    step_no    INTEGER,
    message    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    step_id     INTEGER PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,     -- position of the step's first event in the run log
    step_no     INTEGER NOT NULL,     -- step number in the plan
    action      TEXT NOT NULL,
    plate_id    TEXT NOT NULL,
    source      TEXT,
    destination TEXT,
    status      TEXT NOT NULL,        -- ok, failed or interrupted (by a fault or a crash)
    UNIQUE (run_id, seq)
);
CREATE TABLE IF NOT EXISTS faults (
    fault_id   INTEGER PRIMARY KEY,
    run_id     TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    code       TEXT NOT NULL,         -- PLATE_DROPPED, STATION_BUSY, PLATE_MISPLACED, ...
    step_no    INTEGER,
    plate_id   TEXT,
    station_id TEXT,
    injected   INTEGER NOT NULL,      -- 1 when the injector really caused it
    detected   INTEGER NOT NULL,      -- 1 when the cell noticed it through its own sensors
    outcome    TEXT NOT NULL,         -- recovered, escalated, unresolved, undetected, not_applied
    UNIQUE (run_id, code, step_no)
);
CREATE TABLE IF NOT EXISTS recoveries (
    recovery_id INTEGER PRIMARY KEY,
    fault_id    INTEGER NOT NULL REFERENCES faults (fault_id) ON DELETE CASCADE,
    action      TEXT NOT NULL,
    attempt     INTEGER NOT NULL,
    ok          INTEGER NOT NULL,     -- 1 or 0
    detail      TEXT
);
CREATE INDEX IF NOT EXISTS steps_by_run ON steps (run_id);
CREATE INDEX IF NOT EXISTS faults_by_run ON faults (run_id);
CREATE INDEX IF NOT EXISTS issues_by_attempt ON plan_issues (attempt_id);
CREATE INDEX IF NOT EXISTS recoveries_by_fault ON recoveries (fault_id);
"""


class HistoryError(ValueError):
    """The history database or a run log cannot be used; the message is safe to show."""


@dataclass
class LoadResult:
    loaded: int = 0
    skipped: list[tuple[Path, str]] = field(default_factory=list)


@dataclass
class _Fault:
    step_no: int | None
    plate_id: str | None = None
    station_id: str | None = None
    injected: bool = False
    detected: bool = False
    escalated: bool = False
    recoveries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        if not self.detected:
            return "undetected" if self.injected else "not_applied"
        if self.escalated:
            return "escalated"
        if self.recoveries and self.recoveries[-1]["ok"]:  # the last result wins
            return "recovered"
        return "unresolved"


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database for writing and create any missing tables."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")  # SQLite leaves foreign keys off by default
        conn.executescript(SCHEMA)
    except sqlite3.DatabaseError as exc:
        conn.close()
        raise HistoryError(f"{db_path} cannot be used as a run history database: {exc}") from exc
    return conn


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    """Open an existing database so that no query can change it."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise HistoryError(f"{db_path} does not exist yet; run \`labcell history load\` first")
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def read_log(path: Path) -> list[Event]:
    """Read one run log. A half-written last line (a crash) is dropped, not an error."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    events: list[Event] = []
    for number, line in enumerate(lines, start=1):
        try:
            events.append(Event.model_validate_json(line))
        except ValidationError as exc:
            if number == len(lines) and events:
                break
            raise HistoryError(f"line {number} is not a run event") from exc
    if not events:
        raise HistoryError("the log is empty")
    if len({e.run_id for e in events}) != 1:
        raise HistoryError("the log mixes events from more than one run")
    return events


def _collect_faults(events: list[Event]) -> dict[tuple[str, int | None], _Fault]:
    """Join what the injector did to what the cell noticed, by (code, step)."""
    faults: dict[tuple[str, int | None], _Fault] = {}

    def entry(code: str, step_no: int | None) -> _Fault:
        return faults.setdefault((code, step_no), _Fault(step_no))

    for event in events:
        p = event.payload
        if event.type == EventType.FAULT_INJECTED:
            fault = entry(CODE_BY_KIND[p["kind"]], p["step_id"])
            fault.injected = fault.injected or bool(p["applied"])
        elif event.type == EventType.FAULT_DETECTED:
            fault = entry(p["code"], p["step_id"])
            fault.detected = True
        elif event.type == EventType.RECOVERY_RESULT:
            entry(p["code"], p["step_id"]).recoveries.append(p)
            continue
        elif event.type == EventType.ESCALATED:
            known = faults.get((p["reason"], p.get("step_id")))
            if known is not None:  # a plan escalation has no fault row
                known.escalated = True
            continue
        else:
            continue
        fault.plate_id = fault.plate_id or p.get("plate_id")
        fault.station_id = fault.station_id or p.get("station_id")
    return faults


def _insert_steps(conn: sqlite3.Connection, run_id: str, events: list[Event]) -> None:
    open_rows: dict[int, int] = {}  # step number -> row still waiting for its result
    for event in events:
        p = event.payload
        if event.type == EventType.STEP_STARTED:
            cursor = conn.execute(
                "INSERT INTO steps (run_id, seq, step_no, action, plate_id, source, destination,"
                " status) VALUES (?, ?, ?, ?, ?, ?, ?, 'interrupted')",
                (
                    run_id,
                    event.seq,
                    p["step_id"],
                    p["action"],
                    p["labware_id"],
                    p.get("source"),
                    p.get("destination"),
                ),
            )
            open_rows[p["step_id"]] = int(cursor.lastrowid or 0)
        elif event.type in (EventType.STEP_COMPLETED, EventType.STEP_FAILED):
            row = open_rows.pop(p["step_id"], None)
            status = "ok" if event.type == EventType.STEP_COMPLETED else "failed"
            conn.execute("UPDATE steps SET status = ? WHERE step_id = ?", (status, row))


def load_events(conn: sqlite3.Connection, events: list[Event]) -> None:
    """Load one run in a single transaction: either all of it is saved or none of it."""
    first = events[0]
    run_id = first.run_id
    by_type = {e.type: e.payload for e in events}  # used only for events that happen once
    finished = by_type.get(EventType.RUN_FINISHED, {})
    is_metrics = first.ts == FIXED_EPOCH
    mode = by_type.get(EventType.RUN_STARTED, {}).get("mode", "request")
    matches = finished.get("belief_matches")
    with conn:  # commits on success, rolls back on any exception
        conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))  # cascades to every table
        conn.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                "metrics" if is_metrics else mode,
                None if is_metrics else first.ts.strftime("%Y-%m-%d %H:%M:%S"),
                by_type.get(EventType.REQUEST_RECEIVED, {}).get("text"),
                finished.get("status", "unfinished"),
                finished.get("exit_code"),
                None if matches is None else int(matches),
            ),
        )
        for event in events:
            if event.type != EventType.PLAN_ATTEMPT:
                continue
            p = event.payload
            cursor = conn.execute(
                "INSERT INTO plan_attempts (run_id, attempt, accepted) VALUES (?, ?, ?)",
                (run_id, p["attempt"], int(p["accepted"])),
            )
            conn.executemany(
                "INSERT INTO plan_issues (attempt_id, code, step_no, message) VALUES (?, ?, ?, ?)",
                [
                    (cursor.lastrowid, i["code"], i.get("step_id"), i["message"])
                    for i in p["issues"]
                ],
            )
        _insert_steps(conn, run_id, events)
        for (code, step_no), fault in _collect_faults(events).items():
            cursor = conn.execute(
                "INSERT INTO faults (run_id, code, step_no, plate_id, station_id, injected,"
                " detected, outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    code,
                    step_no,
                    fault.plate_id,
                    fault.station_id,
                    int(fault.injected),
                    int(fault.detected),
                    fault.outcome,
                ),
            )
            conn.executemany(
                "INSERT INTO recoveries (fault_id, action, attempt, ok, detail)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (cursor.lastrowid, r["action"], r["attempt"], int(r["ok"]), r.get("detail"))
                    for r in fault.recoveries
                ],
            )


def load_logs(conn: sqlite3.Connection, paths: Iterable[Path]) -> LoadResult:
    """Load many logs. A log that cannot be read is reported and skipped, not fatal."""
    result = LoadResult()
    for path in sorted(paths):
        try:
            load_events(conn, read_log(path))
        except (HistoryError, KeyError, UnicodeDecodeError) as exc:
            reason = f"missing field {exc}" if isinstance(exc, KeyError) else str(exc)
            result.skipped.append((path, reason))
        else:
            result.loaded += 1
    return result


def run_query(db_path: Path, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run one query on a read-only connection. Returns column names and rows."""
    with closing(connect_read_only(db_path)) as conn:
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchall()
        except (sqlite3.Error, sqlite3.Warning) as exc:
            raise HistoryError(f"SQL error: {exc}") from exc
        return [c[0] for c in cursor.description or ()], rows


def export_csv(db_path: Path, out_dir: Path) -> list[Path]:
    """Write one CSV per table, for Tableau or a spreadsheet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for table in TABLES:  # fixed names, never user text
        columns, rows = run_query(db_path, f"SELECT * FROM {table}")
        path = out_dir / f"{table}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)
        paths.append(path)
    return paths
`,d=`"""Error catalogue: every way a plan can be rejected, and the validator layer that owns it.

Layer 1, schema:   MALFORMED_JSON, SCHEMA_INVALID, DUPLICATE_STEP_ID, PLAN_TOO_LARGE
Layer 2, names:    UNKNOWN_STATION, UNKNOWN_SLOT, UNKNOWN_LABWARE
Layer 3, dry run:  PLATE_NOT_AT_SOURCE, SLOT_OCCUPIED
Layer 4, safety:   WRONG_STATION, PARAM_OUT_OF_RANGE
Run time, sim:     UNREACHABLE, PLACEMENT_FAILED, MOTION_TIMEOUT
                   (raised by PyBulletSim, reported by the executor)
Faults (observed): PLATE_DROPPED, PLATE_MISPLACED, STATION_BUSY
                   (found by comparing what the sim sensed with what the plan expected)
Escalation:        PLAN_ATTEMPTS_EXHAUSTED, PLANNER_GAVE_UP
                   (the planner used all its attempts, or refused to repair a rejected plan
                   before then; either way no safe plan exists, nothing moves, and the run
                   escalates with exit 3)

Each Issue carries a code, the step it belongs to (None for plan-wide problems), and a message
written so that both a person and, later, an LLM can act on it.
"""

from enum import StrEnum

from labcell.base import StrictModel


class ErrorCode(StrEnum):
    # schema
    MALFORMED_JSON = "MALFORMED_JSON"
    SCHEMA_INVALID = "SCHEMA_INVALID"
    DUPLICATE_STEP_ID = "DUPLICATE_STEP_ID"
    PLAN_TOO_LARGE = "PLAN_TOO_LARGE"
    # names
    UNKNOWN_STATION = "UNKNOWN_STATION"
    UNKNOWN_SLOT = "UNKNOWN_SLOT"
    UNKNOWN_LABWARE = "UNKNOWN_LABWARE"
    # dry run
    PLATE_NOT_AT_SOURCE = "PLATE_NOT_AT_SOURCE"
    SLOT_OCCUPIED = "SLOT_OCCUPIED"
    # safety
    WRONG_STATION = "WRONG_STATION"
    PARAM_OUT_OF_RANGE = "PARAM_OUT_OF_RANGE"
    # simulator (run time)
    UNREACHABLE = "UNREACHABLE"
    PLACEMENT_FAILED = "PLACEMENT_FAILED"
    MOTION_TIMEOUT = "MOTION_TIMEOUT"
    # faults (observed)
    PLATE_DROPPED = "PLATE_DROPPED"
    PLATE_MISPLACED = "PLATE_MISPLACED"
    STATION_BUSY = "STATION_BUSY"
    # escalation
    PLAN_ATTEMPTS_EXHAUSTED = "PLAN_ATTEMPTS_EXHAUSTED"
    PLANNER_GAVE_UP = "PLANNER_GAVE_UP"


class Issue(StrictModel):
    code: str
    step_id: int | None
    message: str


class Fault(StrictModel):
    """A mismatch between what a step expected and what the simulator sensed afterwards."""

    code: str
    step_id: int
    plate_id: str
    station_id: str | None = None
    expected: str
    observed: str
    observed_slot: str | None = None
    # x, y, z in metres, then roll, pitch, yaw in radians
    pose: tuple[float, float, float, float, float, float] | None = None
`,f=`"""Monitor: detect faults by reading simulator sensors only.

It imports nothing from labcell.faults on purpose: detection reads sensors only, so it would
still work if the injector were replaced by a real broken instrument.
"""

from __future__ import annotations

from labcell.issues import ErrorCode, Fault
from labcell.plan import Step
from labcell.sim.base import SimBackend, SimError
from labcell.world import World, WorldConfig, parse_slot


def stations_touched(cfg: WorldConfig, step: Step) -> list[str]:
    """Stations the arm or an instrument must use for this step, in order, without repeats."""
    slots = [step.source]
    destination = getattr(step, "destination", None)
    if destination:
        slots.append(destination)
    stations: list[str] = []
    for slot in slots:
        station = parse_slot(slot).station
        if station not in stations:
            stations.append(station)
    return stations


def check_before_step(sim: SimBackend, belief: World, step: Step) -> Fault | None:
    """Ask the station-status sensors, then (for moves) the barcode reader at the source slot."""
    for station in stations_touched(belief.config, step):
        if sim.station_status(station) == "busy":
            return Fault(
                code=ErrorCode.STATION_BUSY,
                step_id=step.step_id,
                plate_id=step.labware_id,
                station_id=station,
                expected="idle",
                observed="busy",
            )
    # Busy first, then the barcode: a swap must report PLATE_MISPLACED, never the legacy
    # PLATE_NOT_AT_SOURCE check in the executor.
    if step.action == "move":
        plate = belief.config.plate(step.labware_id)
        if plate is not None:
            seen = sim.read_barcode(step.source)
            if seen != plate.barcode:
                return Fault(
                    code=ErrorCode.PLATE_MISPLACED,
                    step_id=step.step_id,
                    plate_id=step.labware_id,
                    expected=plate.barcode,
                    observed=seen or "no plate",
                    observed_slot=step.source,
                )
    return None


def _off_slot_text(sim: SimBackend, plate_id: str) -> str:
    pose = sim.plate_pose(plate_id)
    if pose is None:
        return "not in a slot"
    return f"off-slot at ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})"


def observed_locations(sim: SimBackend, cfg: WorldConfig) -> dict[str, str]:
    """Where the sensors say every plate is right now."""
    return {p.id: sim.plate_slot(p.id) or _off_slot_text(sim, p.id) for p in cfg.plates}


def check_after_transfer(
    sim: SimBackend, belief: World, step: Step, error: SimError | None
) -> Fault | None:
    """After a move: did the plate end up where the step meant it to? Sensors only.

    A failed placement (or a plate that is not in the destination even with no error) is a
    PLATE_DROPPED fault, reported with where the plate really is.
    """
    if step.action != "move":
        return None
    if error is not None and error.code != ErrorCode.PLACEMENT_FAILED:
        return None
    slot = sim.plate_slot(step.labware_id)
    if error is None and slot == step.destination:
        return None
    pose = sim.plate_pose(step.labware_id)
    observed = slot or _off_slot_text(sim, step.labware_id)
    if sim.plate_support(step.labware_id) == "airborne":
        observed += " (not resting)"
    return Fault(
        code=ErrorCode.PLATE_DROPPED,
        step_id=step.step_id,
        plate_id=step.labware_id,
        expected=step.destination,
        observed=observed,
        observed_slot=slot,
        pose=tuple(pose) if pose else None,  # type: ignore[arg-type]
    )


def check_after_failed_carry(sim: SimBackend, step: Step, error: SimError) -> Fault | None:
    """A move failed for a reason other than placement: did the plate leave the source anyway?

    A motion timeout or an unreachable waypoint partway through a carry releases the grasp, so the
    plate can end up on the table or the floor. Sensors only: if the plate is neither where the
    step started nor where it was going, report where it really is (WR-03). The fault keeps the
    sim's own error code, because the arm failed, not the grasp.
    """
    if step.action != "move" or error.code == ErrorCode.PLACEMENT_FAILED:
        return None
    slot = sim.plate_slot(step.labware_id)
    if slot in (step.source, step.destination):
        return None
    pose = sim.plate_pose(step.labware_id)
    observed = slot or _off_slot_text(sim, step.labware_id)
    if sim.plate_support(step.labware_id) == "airborne":
        observed += " (not resting)"
    return Fault(
        code=error.code or "SIM_ERROR",
        step_id=step.step_id,
        plate_id=step.labware_id,
        expected=step.destination,
        observed=observed,
        observed_slot=slot,
        pose=tuple(pose) if pose else None,  # type: ignore[arg-type]
    )
`,p=`"""Plan schema: what a planner may propose. Numeric limits live in actions.py, not here."""

from typing import Annotated, Literal

from pydantic import Field, Strict

from labcell.base import StrictModel

MAX_STEPS = 50

# Strict numbers: by default pydantic turns \`true\` into 1.0 and "1" into 1. For a schema whose job
# is to reject sloppy planner output, a number must be a JSON number. (Strict floats still accept
# whole numbers like 50.)
StepId = Annotated[int, Strict(), Field(ge=1)]
Number = Annotated[float, Strict()]


class Move(StrictModel):
    step_id: StepId
    action: Literal["move"]
    labware_id: str
    source: str
    destination: str


class DispenseParams(StrictModel):
    volume_ul: Number


class IncubateParams(StrictModel):
    temperature_c: Number
    duration_min: Number


class ReadParams(StrictModel):
    wavelength_nm: Number


class Dispense(StrictModel):
    """Dispense liquid into a plate. \`source\` is the slot where it happens."""

    step_id: StepId
    action: Literal["dispense"]
    labware_id: str
    source: str
    params: DispenseParams


class Incubate(StrictModel):
    """Incubate a plate. \`source\` is the slot where it happens."""

    step_id: StepId
    action: Literal["incubate"]
    labware_id: str
    source: str
    params: IncubateParams


class Read(StrictModel):
    """Read a plate. \`source\` is the slot where it happens."""

    step_id: StepId
    action: Literal["read"]
    labware_id: str
    source: str
    params: ReadParams


# No numeric bounds here: ranges are owned by the registry in actions.py (WLD-02).
Step = Annotated[Move | Dispense | Incubate | Read, Field(discriminator="action")]


class Plan(StrictModel):
    steps: Annotated[list[Step], Field(min_length=1, max_length=MAX_STEPS)]
`,m=`"""Planners turn a plain-language request into a Plan."""
`,h=`"""Planner interface shared by the offline planner and (later) the Claude planner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from labcell.plan import Plan
from labcell.world import World

if TYPE_CHECKING:
    from labcell.repair import RepairContext, ReplanContext


class PlanningRefused(Exception):
    """The planner could not turn the request into a plan; \`reason\` says why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class PlanSchemaInvalid(Exception):
    """The planner did submit a plan, but it does not fit the Plan schema (e.g. step_id 0).

    Not a refusal: plan_with_repair records it as a rejected attempt with a SCHEMA_INVALID issue
    and sends that issue back, like any validator issue. Not "unavailable" either: the planner
    answered in the right shape (a submit_plan call), only the content was wrong.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class PlannerUnavailable(Exception):
    """The planner could not be used at all (API down, bad key, a reply that is not a plan
    submission at all, such as a wrong tool or a cut-off reply): not a refusal.

    Deliberately NOT a subclass of PlanningRefused: plan_with_repair catches PlanningRefused, and
    an outage must not look like Claude giving up on the request (D-07).
    """

    def __init__(self, kind: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code


class Planner(Protocol):
    name: str

    def plan(self, request: str, world: World) -> Plan: ...

    def repair(self, ctx: RepairContext) -> Plan: ...

    def replan(self, ctx: ReplanContext) -> Plan: ...
`,g=`"""Claude model ids and prices live here and nowhere else (D-05).

Prices are ESTIMATES: USD per million tokens, copied from
https://platform.claude.com/docs/en/about-claude/pricing (read 2026-12-01). Check that page
before quoting a cost. Cache write is the 5-minute write rate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, NamedTuple

DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
MODEL_ENV_VAR = "LABCELL_CLAUDE_MODEL"


class ModelPrice(NamedTuple):
    """USD per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


# Source: https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-01 (re-checked
# the same day during code review).
# Haiku's higher price for prompts over 100k tokens does not apply: prompts here are a few
# thousand tokens.
# Cache write (5-minute) is 1.25x input on every model. The cache-read multiplier is NOT the same
# for every model; the page lists it per model: Haiku 5.5 0.1x, Sonnet 5.5 and Opus 5.5 0.05x,
# Fable 5.2 0.025x. test_pricing.py pins each ratio so a typo in one row fails.
MODEL_PRICES: Mapping[str, ModelPrice] = MappingProxyType(
    {
        "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.125, 0.01),
        "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 2.50, 0.10),
        "claude-opus-5-5": ModelPrice(4.00, 20.00, 5.00, 0.20),
        "claude-fable-5-2": ModelPrice(8.00, 40.00, 10.00, 0.20),
    }
)


@dataclass
class ClaudeUsage:
    """Token and time totals across every API call of one run."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    elapsed_s: float = 0.0

    @property
    def total_input_tokens(self) -> int:
        """input_tokens excludes cache tokens, so the real input is all three."""
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def add(self, usage: Any, elapsed_s: float) -> None:
        for name in (
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        ):
            setattr(self, name, getattr(self, name) + (getattr(usage, name, 0) or 0))
        self.calls += 1
        self.elapsed_s += elapsed_s

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_cost_usd(model: str, usage: ClaudeUsage) -> float | None:
    """Estimated cost in USD, or None for a model not in the table (never a guess)."""
    price = MODEL_PRICES.get(model)
    if price is None:
        return None
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_creation_input_tokens * price.cache_write
        + usage.cache_read_input_tokens * price.cache_read
    ) / 1e6
`,_=`"""Rule-based keyword planner: no language understanding, just regexes (D-06).

It rewrites everyday wording (wording.py), finds one plate ID or "every plate", then walks the step
words in the order they appear. Anything it does not recognise
becomes a PlanningRefused with a specific reason, never a guess.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from labcell.actions import ACTIONS, DEFAULT_PARAMS
from labcell.plan import MAX_STEPS, Dispense, Incubate, Move, Plan, Read, Step
from labcell.planners.base import PlanningRefused
from labcell.planners.unsafe import FIX_BY_CODE, MISTAKES, UNSAFE_KINDS
from labcell.planners.wording import ALL_PLATES, FULL_WORKFLOW, normalize, refuse_if_unclear
from labcell.rng import RunRng
from labcell.world import World, parse_slot

if TYPE_CHECKING:
    from labcell.repair import RepairContext, ReplanContext

EXAMPLE_REQUESTS: tuple[str, ...] = (
    "run plate P1 through dispense, incubate, and read",
    "P2: incubate then read",
    "move P3 to the reader",
)

# Word in the request -> station KIND (not station id), so the planner works with any station ids
# in world.yaml. Longest phrases first so "plate reader" wins over "reader".
STATION_WORDS: tuple[tuple[str, str], ...] = (
    ("plate reader", "plate_reader"),
    ("plate_reader", "plate_reader"),
    ("liquid handler", "liquid_handler"),
    ("liquid_handler", "liquid_handler"),
    ("plate hotel", "plate_hotel"),
    ("incubator", "incubator"),
    ("reader", "plate_reader"),
    ("hotel", "plate_hotel"),
)

# \\b on both sides: whole words only, so "photelier" does not match "hotel".
_STATION_RE = re.compile(r"\\b(?:" + "|".join(re.escape(w) for w, _ in STATION_WORDS) + r")\\b")
_KIND_BY_WORD = dict(STATION_WORDS)
_TOKEN_RE = re.compile(r"\\b(dispense|incubate|read|move|return)\\b")

# Operation word -> (station kind it needs, step model).
_OPERATIONS = {
    "dispense": ("liquid_handler", Dispense),
    "incubate": ("incubator", Incubate),
    "read": ("plate_reader", Read),
}


class RuleBasedPlanner:
    name = "rule-based"

    def __init__(self, unsafe: str | None = None, rng: RunRng | None = None) -> None:
        if unsafe not in (None, "random", "stubborn", *UNSAFE_KINDS):
            raise ValueError(f"unknown unsafe mode: {unsafe}")
        self.unsafe = unsafe
        self.rng = rng or RunRng(0)
        self.mistake: str | None = None  # the kind chosen by the last plan() in unsafe mode

    def plan(self, request: str, world: World) -> Plan:
        refuse_if_unclear(request)
        text = normalize(request)
        plates = self._find_plates(text, world)
        if FULL_WORKFLOW in text:
            if any(t.group(1) in _OPERATIONS for t in _TOKEN_RE.finditer(text)):
                raise PlanningRefused("name either every machine or the steps, not both")
            text = " ".join(_OPERATIONS)
        w = world.copy()
        steps: list[Step] = []
        for plate in plates:  # one plate at a time: each is home again before the next starts
            self._plan_plate(plate, text, w, steps)
        if not steps:
            raise PlanningRefused("no supported steps found")
        plan = Plan(steps=steps)
        return self._make_mistake(plan, world) if self.unsafe else plan

    @staticmethod
    def _plan_plate(plate: str, lower: str, w: World, steps: list[Step]) -> None:
        """Append this plate's steps to \`steps\`, applying each one to \`w\`."""
        world = w
        tokens = list(_TOKEN_RE.finditer(lower))
        if not tokens:
            raise PlanningRefused("no supported steps found")
        home = world.config.plate(plate).home  # type: ignore[union-attr]

        def add_step(step: Step) -> None:
            # Refuse here, before Plan(...) would raise a pydantic ValidationError on max_length.
            if len(steps) >= MAX_STEPS:
                raise PlanningRefused(f"request needs more than the {MAX_STEPS}-step limit")
            ACTIONS[step.action].apply(w, step)
            steps.append(step)

        def add_move(kind: str) -> None:
            """Move the plate to a station of this kind (for a plate hotel: its own home slot)."""
            current = w.location(plate)
            if kind == "plate_hotel":
                destination = home
            else:
                stations = world.config.station_ids_of_kind(kind)
                if not stations:
                    raise PlanningRefused(f"no {kind} in this lab")
                if parse_slot(current).station in stations:  # type: ignore[arg-type]
                    return  # already at a station of this kind
                free = [slot for station in stations for slot in w.free_slots(station)]
                if not free:
                    raise PlanningRefused(f"no free slot at any {kind}")
                destination = free[0]
            if destination == current:
                return
            step = Move(
                step_id=len(steps) + 1,
                action="move",
                labware_id=plate,
                source=current,  # type: ignore[arg-type]
                destination=destination,
            )
            add_step(step)

        def add_operation(action: str) -> None:
            kind, model = _OPERATIONS[action]
            add_move(kind)
            step = model(
                step_id=len(steps) + 1,
                action=action,
                labware_id=plate,
                source=w.location(plate),  # type: ignore[arg-type]
                params=DEFAULT_PARAMS[action],  # type: ignore[arg-type]
            )
            add_step(step)

        for i, tok in enumerate(tokens):
            end = tokens[i + 1].start() if i + 1 < len(tokens) else len(lower)
            if tok.group(1) == "return":
                # "take it back to the reader" names a real destination; plain "return" is home.
                m = _STATION_RE.search(lower, tok.end(), end)
                add_move(_KIND_BY_WORD[m.group(0)] if m else "plate_hotel")
                continue
            if tok.group(1) in _OPERATIONS:
                add_operation(tok.group(1))
                continue
            m = _STATION_RE.search(lower, tok.end(), end)
            if m is None:
                raise PlanningRefused("'move' needs a destination station")
            add_move(_KIND_BY_WORD[m.group(0)])

        if w.location(plate) != home:  # D-08: always put the plate back
            add_move("plate_hotel")

    def _make_mistake(self, plan: Plan, world: World) -> Plan:
        """Unsafe mode (demo): edit the correct plan so it breaks one validator rule."""
        if self.unsafe in UNSAFE_KINDS:
            kind = self.unsafe
            if not MISTAKES[kind].applicable(plan, world):
                raise PlanningRefused(f"unsafe mode {kind} does not apply to this request")
        else:  # "random" and "stubborn" pick among the mistakes that fit this plan
            fitting = [k for k in UNSAFE_KINDS if MISTAKES[k].applicable(plan, world)]
            if not fitting:
                raise PlanningRefused("unsafe mode has no mistake that applies to this request")
            kind = fitting[int(self.rng.draw("planner").integers(len(fitting)))]
        self.mistake = kind
        return MISTAKES[kind].inject(plan, world)

    def repair(self, ctx: RepairContext) -> Plan:
        """Fix each rejected step from its structured issue (never by parsing the message text)."""
        if ctx.previous_plan is None:  # only a planner whose output can fail the schema
            raise PlanningRefused("no plan to repair")
        if self.unsafe == "stubborn":  # D-08: the demo planner that never learns
            return ctx.previous_plan
        plan = ctx.previous_plan
        for issue in ctx.issues:
            mistake = FIX_BY_CODE.get(issue.code)
            if mistake is None:
                raise PlanningRefused(f"cannot repair {issue.code}")
            plan = mistake.fix(plan, issue, ctx.world)
        return plan

    def replan(self, ctx: ReplanContext) -> Plan:
        """Rewrite the unfinished steps from where the plate really is (ctx.world is resynced)."""
        cfg = ctx.world.config
        w = ctx.world.copy()
        steps: list[Step] = []
        for step in ctx.original_plan.steps:
            if step.step_id in ctx.completed_step_ids:
                continue
            # Every plate, not only the faulty one: a swap moves two, and "every plate" uses both.
            plate = step.labware_id
            home = cfg.plate(plate).home  # type: ignore[union-attr]
            found = ctx.world.location(plate)
            current = w.location(plate)
            if current is None:
                raise PlanningRefused(f"{plate} is not in any slot")
            update: dict[str, str] = {"source": current}
            if step.action == "move":
                destination = step.destination
                # home is a preference, not a promise, after a swap
                if destination == home and w.occupant(home) not in (None, plate):
                    if found is not None and w.occupant(found) in (None, plate):
                        destination = found
                    else:
                        free = w.free_slots(parse_slot(home).station)
                        if not free:
                            raise PlanningRefused(f"no free slot at {parse_slot(home).station}")
                        destination = free[0]
                if destination == current:
                    continue  # nothing to move
                update["destination"] = destination
            step = step.model_copy(update=update)
            try:
                ACTIONS[step.action].apply(w, step)
            except ValueError as exc:
                raise PlanningRefused(f"cannot replan step {step.step_id}: {exc}") from exc
            steps.append(step)
        if not steps:
            raise PlanningRefused("nothing left to replan")
        return Plan(steps=steps)

    @staticmethod
    def _find_plates(request: str, world: World) -> list[str]:
        found = list(
            dict.fromkeys(p.upper() for p in re.findall(r"\\bP\\d+\\b", request, flags=re.IGNORECASE))
        )
        if ALL_PLATES in request and not found:
            return [p.id for p in world.config.plates]
        if ALL_PLATES in request:
            raise PlanningRefused("name either one plate or every plate, not both")
        if not found:
            raise PlanningRefused("no plate ID found")
        if len(found) > 1:
            raise PlanningRefused(
                f"found several plate IDs ({', '.join(found)}); one plate per request"
            )
        if world.config.plate(found[0]) is None:
            raise PlanningRefused(f"unknown plate {found[0]}")
        return found
`,v=`"""Catalogue of deliberate planner mistakes, each with the fix that undoes it (demo, PLN-05).

Each Mistake keeps \`inject\` (make the error) and \`fix\` (repair it) side by side, like the action
registry in actions.py. Fixes read only issue.code, issue.step_id, ACTIONS and the World: never
parse the message text, because the real Claude planner will get the same structured issues (D-06).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from labcell.actions import ACTIONS, DEFAULT_PARAMS
from labcell.issues import ErrorCode, Issue
from labcell.plan import Move, Plan, Step
from labcell.planners.base import PlanningRefused
from labcell.world import World, parse_slot

UNSAFE_KINDS = ("slot_occupied", "wrong_station", "param_out_of_range")


@dataclass(frozen=True)
class Mistake:
    kind: str
    expected_code: str
    applicable: Callable[[Plan, World], bool]
    inject: Callable[[Plan, World], Plan]
    fix: Callable[[Plan, Issue, World], Plan]


def _replay(plan: Plan, world: World, upto: int) -> World:
    """The belief state just before plan.steps[upto] runs (best effort: bad steps are skipped)."""
    w = world.copy()
    for step in plan.steps[:upto]:
        with contextlib.suppress(ValueError):
            ACTIONS[step.action].apply(w, step)
    return w


def _with_step(plan: Plan, index: int, step: Step) -> Plan:
    steps = list(plan.steps)
    steps[index] = step
    return Plan(steps=steps)


def _index_of(plan: Plan, step_id: int | None) -> int:
    for i, step in enumerate(plan.steps):
        if step.step_id == step_id:
            return i
    raise PlanningRefused(f"issue names step {step_id}, which is not in the plan")


# --- slot_occupied -------------------------------------------------------------------------


def _slot_occupied_target(plan: Plan, world: World) -> tuple[int, str] | None:
    """A return-home move that could instead land on a slot another plate holds."""
    cfg = world.config
    for i, step in enumerate(plan.steps):
        if not isinstance(step, Move):
            continue
        plate = cfg.plate(step.labware_id)
        if plate is None or step.destination != plate.home:
            continue
        if any(s.labware_id == step.labware_id for s in plan.steps[i + 1 :]):
            continue  # not the plate's last step: a wrong landing would cause other errors too
        state = _replay(plan, world, i)
        station = parse_slot(step.destination).station
        taken = [
            slot
            for slot in cfg.slots_of(station)  # type: ignore[arg-type]
            if slot != step.destination and state.occupant(slot) not in (None, step.labware_id)
        ]
        if taken:
            return i, taken[0]
    return None


def _slot_occupied_inject(plan: Plan, world: World) -> Plan:
    target = _slot_occupied_target(plan, world)
    assert target is not None
    i, slot = target
    return _with_step(plan, i, plan.steps[i].model_copy(update={"destination": slot}))


def _slot_occupied_fix(plan: Plan, issue: Issue, world: World) -> Plan:
    i = _index_of(plan, issue.step_id)
    step = plan.steps[i]
    if not isinstance(step, Move):
        raise PlanningRefused(f"cannot repair {issue.code} on step {step.step_id}")
    state = _replay(plan, world, i)
    home = world.config.plate(step.labware_id).home  # type: ignore[union-attr]
    if state.occupant(home) is None:
        destination = home
    else:
        free = state.free_slots(parse_slot(step.destination).station)  # type: ignore[arg-type]
        if not free:
            raise PlanningRefused(f"no free slot near {step.destination}")
        destination = free[0]
    return _with_step(plan, i, step.model_copy(update={"destination": destination}))


# --- wrong_station -------------------------------------------------------------------------


def _retarget(plan: Plan, move_index: int, slot: str) -> Plan:
    """Send the move at move_index to \`slot\` and rewrite where the plate is for the steps after."""
    steps = list(plan.steps)
    move = steps[move_index]
    steps[move_index] = move.model_copy(update={"destination": slot})
    for k in range(move_index + 1, len(steps)):
        if steps[k].labware_id != move.labware_id:
            continue
        steps[k] = steps[k].model_copy(update={"source": slot})
        if isinstance(steps[k], Move):
            break  # this move's source is rewritten too; the plate leaves from the new slot
    return Plan(steps=steps)


def _arrival_move(plan: Plan, op_index: int) -> int | None:
    """Index of the latest earlier move that brought the operation's plate to its slot."""
    op = plan.steps[op_index]
    for i in range(op_index - 1, -1, -1):
        step = plan.steps[i]
        if step.labware_id == op.labware_id and isinstance(step, Move):
            return i if step.destination == op.source else None
    return None


def _wrong_station_target(plan: Plan, world: World) -> tuple[int, str] | None:
    cfg = world.config
    for j, op in enumerate(plan.steps):
        if isinstance(op, Move):
            continue
        i = _arrival_move(plan, j)
        if i is None:
            continue
        move = plan.steps[i]
        assert isinstance(move, Move)
        later_move = next(
            (
                s
                for s in plan.steps[j + 1 :]
                if s.labware_id == op.labware_id and isinstance(s, Move)
            ),
            None,
        )
        avoid = {later_move.destination} if later_move is not None else set()
        allowed = ACTIONS[op.action].allowed_station_kinds or frozenset()
        state = _replay(plan, world, i)
        for station in cfg.stations:
            if station.kind in allowed or station.kind == "plate_hotel":
                continue
            if station.id == parse_slot(move.source).station:  # type: ignore[arg-type]
                continue
            free = [s for s in state.free_slots(station.id) if s not in avoid]
            if free:
                return i, free[0]
    return None


def _wrong_station_inject(plan: Plan, world: World) -> Plan:
    target = _wrong_station_target(plan, world)
    assert target is not None
    return _retarget(plan, *target)


def _wrong_station_fix(plan: Plan, issue: Issue, world: World) -> Plan:
    j = _index_of(plan, issue.step_id)
    op = plan.steps[j]
    i = _arrival_move(plan, j)
    if isinstance(op, Move) or i is None:
        raise PlanningRefused(f"cannot repair {issue.code} on step {op.step_id}")
    state = _replay(plan, world, i)
    allowed = ACTIONS[op.action].allowed_station_kinds or frozenset()
    for station in world.config.stations:
        if station.kind in allowed:
            free = state.free_slots(station.id)
            if free:
                return _retarget(plan, i, free[0])
    raise PlanningRefused(f"no free station for {op.action}")


# --- param_out_of_range --------------------------------------------------------------------


def _first_operation(plan: Plan) -> int | None:
    return next((i for i, s in enumerate(plan.steps) if not isinstance(s, Move)), None)


def _param_applicable(plan: Plan, world: World) -> bool:
    return _first_operation(plan) is not None


def _param_inject(plan: Plan, world: World) -> Plan:
    i = _first_operation(plan)
    assert i is not None
    step = plan.steps[i]
    name = sorted(step.params.model_dump())[0]
    value = ACTIONS[step.action].param_ranges[name].high * 1.5
    params = step.params.model_copy(update={name: value})
    return _with_step(plan, i, step.model_copy(update={"params": params}))


def _param_fix(plan: Plan, issue: Issue, world: World) -> Plan:
    i = _index_of(plan, issue.step_id)
    step = plan.steps[i]
    if isinstance(step, Move):
        raise PlanningRefused(f"cannot repair {issue.code} on step {step.step_id}")
    fixes = {}
    for name, rng in ACTIONS[step.action].param_ranges.items():
        if not rng.low <= getattr(step.params, name) <= rng.high:
            fixes[name] = DEFAULT_PARAMS[step.action][name]
    return _with_step(
        plan, i, step.model_copy(update={"params": step.params.model_copy(update=fixes)})
    )


MISTAKES: Mapping[str, Mistake] = MappingProxyType(
    {
        "slot_occupied": Mistake(
            "slot_occupied",
            ErrorCode.SLOT_OCCUPIED,
            lambda plan, world: _slot_occupied_target(plan, world) is not None,
            _slot_occupied_inject,
            _slot_occupied_fix,
        ),
        "wrong_station": Mistake(
            "wrong_station",
            ErrorCode.WRONG_STATION,
            lambda plan, world: _wrong_station_target(plan, world) is not None,
            _wrong_station_inject,
            _wrong_station_fix,
        ),
        "param_out_of_range": Mistake(
            "param_out_of_range",
            ErrorCode.PARAM_OUT_OF_RANGE,
            _param_applicable,
            _param_inject,
            _param_fix,
        ),
    }
)
assert tuple(MISTAKES) == UNSAFE_KINDS

FIX_BY_CODE: Mapping[str, Mistake] = MappingProxyType(
    {m.expected_code: m for m in MISTAKES.values()}
)
`,y=`"""Everyday wording for the rule-based planner: still regexes, no language understanding.

\`normalize\` rewrites friendly phrases into the planner's own vocabulary ("plate two" -> "P2",
"warm up" -> "incubate"). \`refuse_if_unclear\` stops a request whose meaning the planner would
otherwise lose without saying so, such as "don't", "at 60 degrees" or "shake it".
"""

from __future__ import annotations

import re

from labcell.planners.base import PlanningRefused

ALL_PLATES = "allplates"  # stands for "every plate" after normalize()
FULL_WORKFLOW = "fullworkflow"  # stands for "through every machine" after normalize()

_NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_NUM = r"(?:\\d+|" + "|".join(_NUMBER_WORDS) + r")"
_PLATE_LIST = re.compile(
    rf"\\bplates?\\s+(?:number\\s+|no\\.\\s*|#\\s*)?({_NUM}(?:(?:\\s*(?:,|&)\\s*|\\s*,?\\s+and\\s+){_NUM}\\b)*)\\b"
)

# Applied in order. "put it back" must become "return" before "put" becomes "move".
_REPHRASE: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), word)
    for pattern, word in (
        (
            r"\\b(?:every|each|all)(?:\\s+(?:of|the|my|single|four|4))*\\s+plates?\\b",
            f" {ALL_PLATES} ",
        ),
        (
            r"\\b(?:every|each|all)(?:\\s+(?:of|the|single|four|4))*\\s+"
            r"(?:machine|station|instrument|step)s?\\b|\\b(?:full|whole|entire)\\s+workflow\\b",
            f" {FULL_WORKFLOW} ",
        ),
        (
            rf"\\b(?:put|take|bring|move|send|carry)\\s+(it|them|p\\d+|{ALL_PLATES})\\s+(?:back|away)\\b",
            r"return \\1",
        ),
        (r"\\breturning\\b", "return"),
        (
            r"\\badd(?:ing)?\\s+(?:some\\s+|the\\s+)?liquid\\b|\\bfill(?:ing)?\\b|\\bdispensing\\b",
            "dispense",
        ),
        (r"\\b(?:warm|heat)(?:ing)?(?:\\s+up)?\\b|\\bincubating\\b", "incubate"),
        (r"\\b(?:measur(?:e|ing)|scan(?:ning)?|reading)\\b", "read"),
        (r"\\b(?:take|bring|put|send|carry|transfer|moving)\\b", "move"),
        (r"\\b(?:shelf|shelves)\\b", "hotel"),
    )
)

_HELP = re.compile(r"\\bwhat (?:can|do) you\\b|\\bhow does (?:this|it) work\\b|^\\W*help\\b")
_NEGATION = re.compile(r"\\b(?:don['\\u2019]?t|do not|not|never|without|except|skip|instead)\\b")
_SETTING = re.compile(
    r"\\b\\d+(?:\\.\\d+)?\\s*(?:°|(?:degrees?|celsius|c|f|min|mins|minutes?|hours?|hrs?|h|seconds?|secs?"
    r"|nm|ul|µl|μl|ml)\\b)|\\b(?:an|half an|one) hour\\b"
)
_REPEAT = re.compile(rf"\\btwice\\b|\\b{_NUM} times\\b")
_ORDER = re.compile(r"\\bafter\\b(?!\\s+(?:that|which)\\b)|\\bbefore that\\b|^\\W*before\\b")
_SHELF_NUMBER = re.compile(rf"\\b(?:shelf|hotel)\\s*/?\\s*(?:number\\s+)?{_NUM}\\b")
_UNSUPPORTED = re.compile(
    r"\\b(shake|spin|centrifuge|seal|unseal|wash|rinse|freeze|cool|chill|mix|stir|weigh|peel|label"
    r"|throw|drop|break|destroy|swap|stack|empty|clean|photograph)\\b"
)

ABILITIES = (
    "dispense (add liquid), incubate (warm up), read (measure), move and return, "
    "for one plate or every plate"
)


def _plate_ids(match: re.Match[str]) -> str:
    numbers = re.findall(_NUM, match.group(1))
    return " and ".join(
        f"p{_NUMBER_WORDS.index(n) + 1 if n in _NUMBER_WORDS else int(n)}" for n in numbers
    )


def refuse_if_unclear(request: str) -> None:
    text = request.lower()
    if _HELP.search(text):
        raise PlanningRefused(f"you asked for help: I can {ABILITIES}")
    if m := _NEGATION.search(text):
        raise PlanningRefused(f'I cannot follow "{m.group(0)}"; say only what should happen')
    if m := _SETTING.search(text):
        raise PlanningRefused(
            f'I cannot change settings such as "{m.group(0).strip()}"; '
            "every step uses its standard setting"
        )
    if m := _REPEAT.search(text):
        raise PlanningRefused(f'I cannot follow "{m.group(0)}"; list each step instead')
    if _ORDER.search(text):
        raise PlanningRefused("I am not sure about the order; list the steps first to last")
    if _SHELF_NUMBER.search(text):
        raise PlanningRefused("I cannot choose a shelf; each plate goes back to its own")
    if m := _UNSUPPORTED.search(text):
        raise PlanningRefused(f"I cannot {m.group(1)} plates; I can {ABILITIES}")


def normalize(request: str) -> str:
    text = _PLATE_LIST.sub(_plate_ids, request.lower())
    for pattern, word in _REPHRASE:
        text = pattern.sub(word, text)
    return text
`,b=`"""Recovery policy: one table says what to do about each kind of fault.

Adding a fault means adding a row to RECOVERY_POLICY (and a sensor in monitor.py), not another
branch in the executor. A code with no row gets DEFAULT_RULE: stop and escalate. This module
never imports labcell.faults: it reacts to what sensors report, not to what was injected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from labcell.events import EventBus, EventType
from labcell.exitcodes import ESCALATION_EXIT_CODE
from labcell.issues import ErrorCode, Fault
from labcell.monitor import check_after_transfer, observed_locations, stations_touched
from labcell.plan import Plan, Step
from labcell.planners.base import PlanningRefused
from labcell.repair import ReplanContext, validate_candidate
from labcell.sim.base import SimBackend, SimError
from labcell.validator import ValidationResult
from labcell.world import World, WorldConfig

if TYPE_CHECKING:
    from labcell.planners.base import Planner

WAIT_INTERVAL_S = 2.0
UPRIGHT_TOL_RAD = 0.1  # a plate tilted more than this is tipped: do not touch it

# A dropped plate may have spilled, so a recovered drop is always flagged for a person (D-11).
INTEGRITY_FLAG = "flag: check sample integrity"


@dataclass(frozen=True)
class Rule:
    action: Literal["wait", "regrasp", "replan", "escalate"]
    max_attempts: int
    note: str = ""


RECOVERY_POLICY: Mapping[str, Rule] = MappingProxyType(
    {
        ErrorCode.STATION_BUSY: Rule("wait", 5, "poll station status every WAIT_INTERVAL_S"),
        ErrorCode.PLATE_MISPLACED: Rule("replan", 1, "resync from barcode scans, replan, validate"),
        ErrorCode.PLATE_DROPPED: Rule("regrasp", 2, INTEGRITY_FLAG),
    }
)
DEFAULT_RULE = Rule("escalate", 0)

# What a person should do next, per fault. Fields: {plate} {station} {where} {code}.
CHECK_TEXT: Mapping[str, str] = MappingProxyType(
    {
        ErrorCode.STATION_BUSY: (
            "Check why {station} is still busy; clear it, then re-run the remaining steps."
        ),
        ErrorCode.PLATE_MISPLACED: (
            "Find {plate} (barcode {barcode}); no scanned slot holds it. "
            "It was last seen at: {where}."
        ),
        ErrorCode.PLATE_DROPPED: (
            "Find {plate} at {where}, inspect it for spills or damage, "
            "and return it to a free slot by hand."
        ),
        ErrorCode.PLAN_ATTEMPTS_EXHAUSTED: (
            "Review the request and the errors above; the planner could not produce a safe plan."
        ),
        ErrorCode.PLANNER_GAVE_UP: (
            "Review the request and the errors above; the planner could not repair the plan."
        ),
    }
)
DEFAULT_CHECK_TEXT = "Inspect the cell; the arm stopped after {code}."


def regrasp_blocker(sim: SimBackend, fault: Fault) -> str | None:
    """Why a dropped plate must not be re-grasped: "tipped", "not resting on a surface", or None.

    Reads the pose and contact sensors only. (Reachability is checked by sim.regrasp itself,
    before any motion, and reported as UNREACHABLE.)
    """
    pose = sim.plate_pose(fault.plate_id)
    if pose is not None and (
        abs(pose.roll) >= UPRIGHT_TOL_RAD or abs(pose.pitch) >= UPRIGHT_TOL_RAD
    ):
        return "tipped"
    if sim.plate_support(fault.plate_id) != "supported":
        return "not resting on a surface"
    return None


@dataclass(frozen=True)
class Decision:
    kind: Literal["retry", "replan", "done"]
    result: ValidationResult | None = None


class Escalated(Exception):
    """Recovery gave up. The arm is frozen; \`payload\` is the ESCALATED event payload."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(str(payload.get("reason")))
        self.payload = payload


class Recoverer:
    def __init__(
        self,
        *,
        sim: SimBackend,
        world_config: WorldConfig,
        bus: EventBus,
        planner: Planner | None = None,
        request: str | None = None,
    ) -> None:
        self.sim = sim
        self.cfg = world_config
        self.bus = bus
        self.planner = planner
        self.request = request
        self.attempts: dict[tuple[str, int], int] = {}  # per instance, never module state
        self._actions: dict[str, Callable[..., Decision]] = {
            "wait": self._wait,
            "replan": self._replan,
            "regrasp": self._regrasp,
            "escalate": self._give_up,
        }

    def handle(
        self,
        fault: Fault,
        step: Step,
        belief: World,
        plan: Plan | None,
        completed_ids: list[int],
    ) -> Decision:
        rule = RECOVERY_POLICY.get(fault.code, DEFAULT_RULE)
        action = self._actions.get(rule.action, self._give_up)
        return action(fault, step, rule, belief, plan, completed_ids)

    def _wait(
        self,
        fault: Fault,
        step: Step,
        rule: Rule,
        belief: World,
        plan: Plan | None,
        completed_ids: list[int],
    ) -> Decision:
        stations = stations_touched(self.cfg, step)
        key = (fault.code, step.step_id)
        for _ in range(rule.max_attempts):
            attempt = self.attempts[key] = self.attempts.get(key, 0) + 1
            info = {
                "code": fault.code,
                "step_id": step.step_id,
                "action": "wait",
                "attempt": attempt,
                "max_attempts": rule.max_attempts,
            }
            self.bus.publish(EventType.RECOVERY_STARTED, info)
            self.sim.wait(WAIT_INTERVAL_S)
            busy = [s for s in stations if self.sim.station_status(s) == "busy"]
            ok = not busy
            self.bus.publish(
                EventType.RECOVERY_RESULT,
                {**info, "ok": ok, "detail": "idle" if ok else "still busy"},
            )
            if ok:
                return Decision("retry")
        raise self.escalate(
            fault,
            tried=[
                f"waited {WAIT_INTERVAL_S:g} s x {rule.max_attempts} polls; "
                f"{fault.station_id} still busy"
            ],
            belief=belief,
        )

    def _regrasp(
        self,
        fault: Fault,
        step: Step,
        rule: Rule,
        belief: World,
        plan: Plan | None,
        completed_ids: list[int],
    ) -> Decision:
        """Pick a dropped plate up from where it lies and finish the move (bounded by the rule).

        Only an upright, supported plate is touched; a tipped or hanging one escalates with no
        motion. A re-grasped plate is flagged "check sample integrity": it may have spilled.
        """
        key = (fault.code, step.step_id)
        tried: list[str] = []
        destination = getattr(step, "destination", None)
        if destination is None:
            raise self.escalate(
                fault, tried=["step has no destination to re-grasp to"], belief=belief
            )
        while self.attempts.get(key, 0) < rule.max_attempts:
            blocker = regrasp_blocker(self.sim, fault)
            if blocker is not None:
                tried.append(f"re-grasp skipped: plate {blocker}")
                raise self.escalate(fault, tried=tried, belief=belief)
            attempt = self.attempts[key] = self.attempts.get(key, 0) + 1
            info = {
                "code": fault.code,
                "step_id": step.step_id,
                "action": "regrasp",
                "attempt": attempt,
                "max_attempts": rule.max_attempts,
            }
            self.bus.publish(EventType.RECOVERY_STARTED, info)
            try:
                self.sim.regrasp(fault.plate_id, destination)
            except SimError as exc:
                if exc.code == ErrorCode.UNREACHABLE:
                    tried.append(f"re-grasp attempt {attempt}: plate out of reach")
                    raise self.escalate(fault, tried=tried, belief=belief) from exc
                if exc.code != ErrorCode.PLACEMENT_FAILED:
                    tried.append(f"re-grasp attempt {attempt}: {exc}")
                    raise self.escalate(fault, tried=tried, belief=belief) from exc
                self.bus.publish(
                    EventType.RECOVERY_RESULT, {**info, "ok": False, "detail": "dropped again"}
                )
                tried.append(f"re-grasp attempt {attempt}: plate dropped again")
                again = check_after_transfer(self.sim, belief, step, exc)
                if again is not None:
                    fault = again
                    continue
            belief.resync_from_observation(self.sim)  # FLT-04: belief equals reality
            self.bus.publish(
                EventType.RECOVERY_RESULT,
                {**info, "ok": True, "detail": "ok", "sample_integrity_check": True},
            )
            return Decision("done")
        raise self.escalate(
            fault,
            tried=tried or [f"re-grasped {rule.max_attempts} time(s); fault came back"],
            belief=belief,
        )

    def _give_up(
        self,
        fault: Fault,
        step: Step,
        rule: Rule,
        belief: World,
        plan: Plan | None,
        completed_ids: list[int],
    ) -> Decision:
        raise self.escalate(
            fault, tried=["no recovery rule for this fault; stopped"], belief=belief
        )

    def _replan(
        self,
        fault: Fault,
        step: Step,
        rule: Rule,
        belief: World,
        plan: Plan | None,
        completed_ids: list[int],
    ) -> Decision:
        """Resync belief from scans, ask the planner for a new plan, validate it, hand it back."""
        key = (fault.code, step.step_id)
        attempt = self.attempts[key] = self.attempts.get(key, 0) + 1
        info = {
            "code": fault.code,
            "step_id": step.step_id,
            "action": "replan",
            "attempt": attempt,
            "max_attempts": rule.max_attempts,
        }
        if attempt > rule.max_attempts:
            raise self.escalate(
                fault,
                tried=[f"replanned {rule.max_attempts} time(s); fault came back"],
                belief=belief,
            )
        self.bus.publish(EventType.RECOVERY_STARTED, info)
        changes = belief.resync_from_observation(self.sim)
        self.bus.publish(
            EventType.WORLD_RESYNCED,
            {
                "reason": fault.code,
                "changes": {slot: [b, a] for slot, (b, a) in changes.items()},
            },
        )
        if belief.location(fault.plate_id) is None:
            raise self.escalate(
                fault, tried=[f"scanned every slot; {fault.plate_id} not found"], belief=belief
            )
        if self.planner is None or self.request is None or plan is None:
            raise self.escalate(fault, tried=["no planner for a hand-written plan"], belief=belief)
        try:
            new_plan = self.planner.replan(
                ReplanContext(self.request, belief.copy(), plan, tuple(completed_ids), fault)
            )
        except PlanningRefused as exc:
            raise self.escalate(
                fault, tried=[f"planner refused to replan: {exc.reason}"], belief=belief
            ) from exc
        result = validate_candidate(new_plan, self.cfg, belief)  # D-10: the one door
        self.bus.publish(
            EventType.VALIDATION_PASSED if result.ok else EventType.VALIDATION_FAILED,
            {
                "layers": [layer.model_dump() for layer in result.layers],
                "issues": [i.model_dump() for i in result.issues],
            },
        )
        if not result.ok:
            codes = ", ".join(sorted({str(i.code) for i in result.issues}))
            raise self.escalate(
                fault, tried=[f"recovery plan rejected by the validator: {codes}"], belief=belief
            )
        self.bus.publish(
            EventType.RECOVERY_RESULT,
            {**info, "ok": True, "detail": f"replanned {len(new_plan.steps)} step(s)"},
        )
        return Decision("replan", result)

    def escalate(self, fault: Fault, tried: list[str], belief: World | None = None) -> Escalated:
        """Freeze: read sensors, move nothing. Publish ESCALATED and return the exception."""
        if belief is not None:
            belief.resync_from_observation(self.sim)  # FLT-04 holds on this path too
        plates = observed_locations(self.sim, self.cfg)
        template = CHECK_TEXT.get(fault.code, DEFAULT_CHECK_TEXT)
        check = template.format(
            plate=fault.plate_id,
            station=fault.station_id or "the station",
            where=plates.get(fault.plate_id, "unknown"),
            barcode=getattr(self.cfg.plate(fault.plate_id), "barcode", "unknown"),
            code=fault.code,
        )
        payload: dict[str, Any] = {
            "reason": str(fault.code),
            "step_id": fault.step_id,
            "plate_id": fault.plate_id,
            "tried": tried,
            "plates": plates,
            "check": check,
            "exit_code": ESCALATION_EXIT_CODE,
        }
        self.bus.publish(EventType.ESCALATED, payload)
        return Escalated(payload)
`,x=`"""All console output lives here (and in cli.py). Rich panels, tables, and event rendering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from labcell.events import Event, EventType
from labcell.exitcodes import ESCALATION_EXIT_CODE
from labcell.issues import Issue
from labcell.plan import Plan
from labcell.planners.pricing import ClaudeUsage, estimate_cost_usd
from labcell.repair import MAX_PLAN_ATTEMPTS, RepairOutcome
from labcell.validator import LAYERS, ValidationResult


def make_console() -> Console:
    return Console(highlight=False)


def render_request(console: Console, text: str) -> None:
    console.print(Panel(Text(text), title="Request", title_align="left"))


def format_params(action: str, params: Mapping[str, float] | None) -> str:
    """One short human-readable params cell, shared by the plan table and execution lines."""
    if not params:
        return "—"
    if action == "dispense":
        return f"{params['volume_ul']:g} µL"
    if action == "incubate":
        return f"{params['temperature_c']:g} °C, {params['duration_min']:g} min"
    if action == "read":
        return f"{params['wavelength_nm']:g} nm"
    return ", ".join(f"{k}={v}" for k, v in params.items())


def render_plan(
    console: Console,
    plan: Plan,
    title: str,
    failing: Iterable[int] | frozenset[int] = frozenset(),
    changed: Iterable[int] | frozenset[int] = frozenset(),
    summary: str | None = None,
) -> None:
    # Plan strings and the title (which can contain a file path) are untrusted. Rich reads a plain
    # str as markup, so "[/x]" would crash the table and "[bold red]P9" would restyle it. Wrapping
    # each one in Text(...) makes Rich print it literally.
    failing = set(failing)
    changed = set(changed)
    title_text = Text(title)
    if summary is not None:
        # The summary is model text: appended as Text, never parsed as markup. A table title is
        # printed above the header and rows, so this sits directly under the title (D-17).
        title_text.append("\\n")
        title_text.append(f"Claude's summary: {summary}", style="italic")
    table = Table(title=title_text)
    for col in ("#", "action", "plate", "from", "to", "params"):
        table.add_column(col)
    for step in plan.steps:
        params = getattr(step, "params", None)
        param_text = format_params(step.action, params.model_dump() if params else None)
        marker = f"✗ {step.step_id}" if step.step_id in failing else str(step.step_id)
        if step.step_id in changed:
            marker += " (changed)"
        table.add_row(
            marker,
            step.action,
            Text(step.labware_id),
            Text(step.source),
            Text(getattr(step, "destination", None) or "—"),
            Text(param_text),
            style="bold red" if step.step_id in failing else None,
        )
    console.print(table)


def render_validation(console: Console, result: ValidationResult) -> None:
    console.print(Text("Validation", style="bold"))
    parts = Text()
    status = {l.name: l.status for l in result.layers}  # noqa: E741
    for name in LAYERS:
        if parts:
            parts.append("  ")
        s = status.get(name, "skipped")
        if s == "passed":
            parts.append(f"✓ {name}", style="green")
        elif s == "failed":
            parts.append(f"✗ {name}", style="red")
        else:
            parts.append(f"– {name}", style="dim")
    console.print(parts)


def render_issue_lines(console: Console, issues: Iterable[Issue]) -> None:
    for issue in issues:
        line = Text()
        line.append(f"{issue.code}", style="bold red")
        line.append(f": {issue.message}")
        console.print(line, soft_wrap=True)


def render_nothing_moved(console: Console) -> None:
    console.print()
    console.print(Text("Nothing moved.", style="bold"))


def render_issues(console: Console, issues: Iterable[Issue]) -> None:
    render_issue_lines(console, issues)
    render_nothing_moved(console)


def render_attempts(
    console: Console,
    outcome: RepairOutcome,
    summary: str | None = None,
    recipient: str = "planner",
) -> None:
    """Show each planning attempt: the plan, the errors, and what went back to the planner."""
    last = len(outcome.attempts)
    for rec in outcome.attempts:
        header = Text(f"Attempt {rec.attempt}/{MAX_PLAN_ATTEMPTS}", style="bold")
        if rec.accepted:
            header.append(" ✓ accepted", style="bold green")
        else:
            header.append(" ✗ rejected", style="bold red")
        console.print(header)
        failing = {i.step_id for i in rec.issues if i.step_id is not None}
        if rec.plan is None:
            console.print(
                Text("Plan could not be read (it did not fit the plan schema)", style="red")
            )
        else:
            render_plan(
                console,
                rec.plan,
                f"Plan, attempt {rec.attempt}",
                failing,
                rec.changed_step_ids,
                summary=summary if rec.accepted else None,
            )
        if not rec.accepted:
            render_issue_lines(console, rec.issues)
            if rec.attempt < last:
                n = len(rec.issues)
                noun = "error" if n == 1 else "errors"
                console.print(Text(f"→ sending {n} {noun} back to {recipient}", style="yellow"))


def render_escalation(console: Console, payload: Mapping[str, Any]) -> None:
    """Red ESCALATED panel: what went wrong, what was tried, where every plate is, what to check.

    Every payload string goes through Text(...) so markup in it prints literally.
    """
    body = Text()
    where = []
    if payload.get("step_id") is not None:
        where.append(f"step {payload['step_id']}")
    if payload.get("plate_id") is not None:
        where.append(f"plate {payload['plate_id']}")
    body.append(str(payload["reason"]), style="bold red")
    if where:
        body.append(f" ({', '.join(where)})")
    body.append("\\n\\nTried:")
    for line in payload.get("tried", []):
        body.append(f"\\n  • {line}")
    body.append("\\n\\nLab right now:")
    for plate, location in payload.get("plates", {}).items():
        body.append(f"\\n  {plate}: {location}")
    body.append(f"\\n\\nCheck: {payload.get('check', '')}")
    body.append(f"\\nexit code {payload.get('exit_code', ESCALATION_EXIT_CODE)}")
    console.print(Panel(body, title="ESCALATED", border_style="red"))


def render_refusal(console: Console, reason: str, examples: Iterable[str]) -> None:
    console.print(Text(f"couldn't turn that into a plan: {reason}", style="red"))
    examples = list(examples)
    if examples:
        console.print("Try one of:")
        for ex in examples:
            console.print(Text(f"  {ex}"))


def render_planner_unavailable(console: Console, message: str) -> None:
    console.print(Text(f"Claude planner unavailable: {message}", style="red"))
    console.print(
        Text(
            "The offline planner was not used, so this run is not mislabelled. "
            "Run without --planner claude to use it."
        )
    )


def render_usage_line(console: Console, model: str, usage: ClaudeUsage) -> None:
    """One line of what Claude cost; the price is an estimate from a dated table (D-18)."""
    cost = estimate_cost_usd(model, usage)
    cost_text = f"~\${cost:.4f} est." if cost is not None else "cost n/a (unknown model)"
    noun = "attempt" if usage.calls == 1 else "attempts"
    console.print(
        Text(
            f"Claude: {usage.calls} {noun} · {usage.total_input_tokens:,} in / "
            f"{usage.output_tokens:,} out tokens · {cost_text} · {usage.elapsed_s:.1f} s"
        )
    )


def render_log_path(console: Console, path: Path) -> None:
    console.print(Text(f"Run log: {path}"), soft_wrap=True)


class ExecutionRenderer:
    """Event subscriber that prints execution progress as steps complete."""

    def __init__(self, console: Console) -> None:
        self.console = console
        self._started = False

    def __call__(self, event: Event) -> None:
        p = event.payload
        if event.type == EventType.STEP_STARTED and not self._started:
            self._started = True
            self.console.print(Text("Execution", style="bold"))
        elif event.type == EventType.MOTION_PHASE:
            self.console.print(Text(f"    {p['phase']}", style="dim"))
        elif event.type == EventType.STEP_COMPLETED:
            if p["action"] == "move":
                line = f"[{p['step_id']}] move {p['labware_id']} {p['source']} → {p['destination']}"
            else:
                text = format_params(p["action"], p.get("params"))
                line = f"[{p['step_id']}] {p['action']} {p['labware_id']} at {p['source']} ({text})"
            suffix = "  ok (recovered)" if p.get("status") == "recovered" else "  ok"
            self.console.print(Text(line + suffix))
        elif event.type == EventType.FAULT_INJECTED and not p.get("applied", True):
            self.console.print(
                Text(
                    f"    fault {p['kind']}@{p['step_id']} not applied: {p['detail']}",
                    style="yellow",
                )
            )
        elif event.type == EventType.FAULT_INJECTED:
            self.console.print(
                Text(
                    f"    [injector] {p['kind']} at step {p['step_id']}: {p['detail']}", style="dim"
                )
            )
        elif event.type == EventType.FAULT_DETECTED:
            self.console.print(Text(f"    ⚠ FAULT DETECTED: {p['code']}", style="yellow"))
            self.console.print(
                Text(f"      {p['plate_id']} {p['observed']} (expected {p['expected']})")
            )
        elif event.type == EventType.RECOVERY_RESULT:
            line = (
                f"    ↻ recovery: {p['action']} "
                f"(attempt {p['attempt']}/{p['max_attempts']})  {p['detail']}"
            )
            if p.get("sample_integrity_check"):
                line += "  (check sample integrity)"
            self.console.print(Text(line, style="green" if p["ok"] else "yellow"))
        elif event.type == EventType.WORLD_RESYNCED:
            for slot, (before, after) in p["changes"].items():
                line = f"      world model updated from scans: {slot}: {before} -> {after}"
                self.console.print(Text(line, style="dim"))
        elif event.type == EventType.ESCALATED:
            render_escalation(self.console, p)
        elif event.type == EventType.STEP_FAILED:
            line = f"[{p['step_id']}] ... failed"
            if p.get("issues"):
                line += f": {p['issues'][0]['code']} {p['issues'][0]['message']}"
            elif p.get("error"):
                line += f": {p['error']}"
            self.console.print(Text(line, style="red"))
`,S=`"""Bounded plan repair: validate, send structured errors back to the planner, validate again.

MAX_PLAN_ATTEMPTS is the only attempt limit; the Claude planner in Phase 4 imports it (D-07).
Every candidate plan goes through validate_candidate, the one validation door (D-10, VAL-04).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from labcell.events import EventBus, EventType
from labcell.issues import ErrorCode, Fault, Issue
from labcell.plan import Plan
from labcell.planners.base import Planner, PlanningRefused, PlanSchemaInvalid
from labcell.validator import LAYERS, LayerResult, ValidationResult, validate
from labcell.world import World, WorldConfig

MAX_PLAN_ATTEMPTS = 3


@dataclass(frozen=True)
class RepairContext:
    """What a planner gets when its plan was rejected: structured issues, never prose to parse."""

    request: str
    world: World
    previous_plan: Plan | None  # None if the planner has not yet submitted a plan that parsed
    issues: tuple[Issue, ...]
    attempt: int
    max_attempts: int


@dataclass(frozen=True)
class ReplanContext:
    """What a planner gets when a fault interrupts a run mid-plan."""

    request: str
    world: World
    original_plan: Plan
    completed_step_ids: tuple[int, ...]
    fault: Fault


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    plan: Plan | None  # None when the submission did not fit the Plan schema
    issues: tuple[Issue, ...]
    accepted: bool
    changed_step_ids: tuple[int, ...]
    repeated: bool


@dataclass(frozen=True)
class RepairOutcome:
    status: Literal["accepted", "exhausted", "refused"]
    result: ValidationResult | None
    attempts: tuple[AttemptRecord, ...]
    refusal_reason: str | None


def validate_candidate(plan: Plan, world_config: WorldConfig, belief: World) -> ValidationResult:
    """The ONE door every candidate plan passes through before anything can run."""
    return validate(plan, world_config, belief)


def _changed_step_ids(previous: Plan | None, plan: Plan | None) -> tuple[int, ...]:
    """Steps whose content differs from the previous attempt (added or removed steps count)."""
    if previous is None or plan is None:
        return ()
    before = {s.step_id: s.model_dump() for s in previous.steps}
    after = {s.step_id: s.model_dump() for s in plan.steps}
    return tuple(sorted(i for i in before.keys() | after.keys() if before.get(i) != after.get(i)))


def _schema_rejection(exc: PlanSchemaInvalid) -> ValidationResult:
    """The same result the validator gives a plan file that fails the schema layer."""
    layers = [LayerResult(name=LAYERS[0], status="failed")]
    layers += [LayerResult(name=name, status="skipped") for name in LAYERS[1:]]
    issue = Issue(code=ErrorCode.SCHEMA_INVALID, step_id=None, message=exc.message)
    return ValidationResult(layers=layers, issues=[issue], plan=None)


def _propose(
    call: Callable[..., Plan], *args: object
) -> tuple[Plan | None, ValidationResult | None]:
    """Ask the planner for a plan. A submission that does not fit the schema is a rejection."""
    try:
        return call(*args), None
    except PlanSchemaInvalid as exc:
        return None, _schema_rejection(exc)


def plan_with_repair(
    planner: Planner,
    request: str,
    belief: World,
    world_config: WorldConfig,
    bus: EventBus,
) -> RepairOutcome:
    """Plan, validate, and on rejection hand the structured issues back, at most 3 attempts.

    PlanningRefused from the first planner.plan call propagates to the caller (today's
    "refused" path). A submission that does not fit the Plan schema (PlanSchemaInvalid) is a
    rejected attempt with a SCHEMA_INVALID issue, sent back like any other issue. A clean first
    attempt publishes no PLAN_ATTEMPT events. This module never prints; the pipeline renders
    the returned attempts.
    """
    plan, rejection = _propose(planner.plan, request, belief)
    if plan is not None:
        bus.publish(
            EventType.PLAN_CREATED, {"planner": planner.name, "plan": plan.model_dump(mode="json")}
        )
    attempts: list[AttemptRecord] = []
    previous: Plan | None = None
    result: ValidationResult | None = None
    for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
        if plan is not None:
            result = validate_candidate(plan, world_config, belief)
        else:
            assert rejection is not None
            result = rejection
        record = AttemptRecord(
            attempt=attempt,
            plan=plan,
            issues=tuple(result.issues),
            accepted=result.ok,
            changed_step_ids=_changed_step_ids(previous, plan),
            repeated=previous is not None and plan == previous,
        )
        attempts.append(record)
        if result.ok and attempt == 1:
            return RepairOutcome("accepted", result, tuple(attempts), None)
        bus.publish(
            EventType.PLAN_ATTEMPT,
            {
                "attempt": attempt,
                "max_attempts": MAX_PLAN_ATTEMPTS,
                "accepted": record.accepted,
                "plan": plan.model_dump(mode="json") if plan is not None else None,
                "issues": [i.model_dump() for i in record.issues],
                "changed_step_ids": list(record.changed_step_ids),
                "repeated": record.repeated,
            },
        )
        if result.ok:
            return RepairOutcome("accepted", result, tuple(attempts), None)
        if attempt == MAX_PLAN_ATTEMPTS:
            break
        if plan is not None:
            previous = plan  # the last plan that parsed, for "changed" and "repeated"
        ctx = RepairContext(
            request,
            belief.copy(),
            previous,
            tuple(result.issues),
            attempt + 1,
            MAX_PLAN_ATTEMPTS,
        )
        try:
            plan, rejection = _propose(planner.repair, ctx)
        except PlanningRefused as exc:
            return RepairOutcome("refused", result, tuple(attempts), exc.reason)
    return RepairOutcome("exhausted", result, tuple(attempts), None)
`,C=`"""Seeded randomness for a whole run: one seed, named streams, stateless keyed draws.

Every random choice (which unsafe mistake the planner makes, which fault is injected, which
scenario runs) asks RunRng for a generator by stream name and key. Nothing is stored between
draws, so a recovery that adds or skips steps cannot shift the draws that come later: the same
seed always gives the same choices. Do not use the \`random\` module or an unseeded generator
anywhere else in the project.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np


class RunRng:
    STREAMS: ClassVar[dict[str, int]] = {"faults": 1, "planner": 2, "scenario": 3}

    def __init__(self, seed: int, scope: tuple[int, ...] = ()) -> None:
        self.seed = seed
        self.scope = scope

    def draw(self, stream: str, *key: int) -> np.random.Generator:
        """A fresh generator for (seed, stream, scope, key); same inputs, same numbers."""
        return np.random.default_rng([self.seed, self.STREAMS[stream], *self.scope, *key])
`,w=`"""Simulation backends: FakeSim now, PyBullet later, behind one SimBackend interface."""
`,T=`"""SimBackend: the interface the executor drives. Every backend must behave the same way."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

from labcell.world import PlatePose, WorldConfig

# The six named phases of one plate transfer, in the order a PyBullet move performs them.
MOTION_PHASES: tuple[str, ...] = ("approach", "grasp", "lift", "move", "place", "retreat")

# A sink the sim calls once per motion phase with (phase, details). It is a constructor option of
# the physics backend, not part of SimBackend, so FakeSim and the contract stay unchanged (D-03).
PhaseSink = Callable[[str, dict[str, Any]], None]


class SimError(Exception):
    """The simulated hardware could not do what was asked.

    \`code\` is an optional stable ErrorCode string (for example UNREACHABLE) the executor turns
    into an Issue; plain refusals shared with FakeSim leave it None.
    """

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


# What a station-status sensor can report.
StationStatus = Literal["idle", "busy"]


# Whether a plate is resting on something or hanging in the air.
Support = Literal["supported", "airborne"]


class SimBackend(Protocol):
    """Everything the executor and monitor may touch: actuators and sensors.

    FaultInjectable (below) changes reality behind the cell's back; only labcell.faults may use it.
    """

    def load(self, world: WorldConfig) -> None: ...

    def transfer(self, plate_id: str, source: str, destination: str) -> None: ...

    def regrasp(self, plate_id: str, destination: str) -> None:
        """Pick the plate from where it actually is, not where the plan thought it was.

        Raises SimError (code UNREACHABLE) if the observed pose or the destination cannot be
        reached, "<destination> is occupied by X" like transfer, PLACEMENT_FAILED if it lands wrong.
        """
        ...

    def run_operation(
        self, op: str, plate_id: str, slot: str, params: dict[str, float]
    ) -> None: ...

    def plate_slot(self, plate_id: str) -> str | None: ...

    def slot_occupant(self, slot: str) -> str | None: ...

    def snapshot(self) -> dict[str, str | None]: ...

    def station_status(self, station_id: str) -> StationStatus: ...

    def wait(self, seconds: float) -> None: ...

    def read_barcode(self, slot: str) -> str | None:
        """A simulated barcode reader: it reports the barcode of the plate physically in the
        slot (None if empty), so a swap is seen as it really is."""
        ...

    def plate_pose(self, plate_id: str) -> PlatePose | None:
        """The plate's measured pose. None only when the backend has no geometry for a plate
        that sits in a slot (FakeSim)."""
        ...

    def plate_support(self, plate_id: str) -> Support:
        """Contact sensor: is the plate resting on something, or airborne?"""
        ...


class FaultInjectable(Protocol):
    """The back door a fault injector uses. Detection code must never depend on this."""

    def set_station_busy(self, station_id: str, seconds: float) -> None: ...

    def plate_slot(self, plate_id: str) -> str | None: ...

    def swap_plates(self, slot_a: str, slot_b: str) -> None:
        """Physically exchange the plates in two slots (either may be empty), as a person could."""
        ...

    def arm_drop(self, plate_id: str, fraction: float) -> None:
        """Make the gripper let go of this plate \`fraction\` of the way through its carry.
        Consumed by the next transfer of that plate."""
        ...
`,E=`"""FakeSim is "reality"; the executor's World is "belief".

It keeps a slot -> plate table and applies moves instantly, with no physics.
"""

from __future__ import annotations

from labcell.issues import ErrorCode
from labcell.sim.base import SimError, StationStatus, Support
from labcell.world import PLATE_FOOTPRINT_M, PlatePose, WorldConfig, format_slot, parse_slot


class FakeSim:
    def __init__(self) -> None:
        self._slots: dict[str, str | None] = {}
        self.operations: list[tuple[str, str, str, dict[str, float]]] = []
        self._busy_remaining: dict[str, float] = {}
        self._barcodes: dict[str, str] = {}  # plate id -> barcode
        # FakeSim has no geometry: a dropped plate gets a deterministic stand-in floor pose.
        self._off_slot: dict[str, PlatePose] = {}
        self._armed_drop: tuple[str, float] | None = None

    def load(self, world: WorldConfig) -> None:
        self._slots = {
            format_slot(st.id, i): None for st in world.stations for i in range(1, st.slots + 1)
        }
        for plate in world.plates:
            self._slots[plate.home] = plate.id
        self.operations = []
        self._busy_remaining = {}
        self._barcodes = {p.id: p.barcode for p in world.plates}
        self._off_slot = {}
        self._armed_drop = None

    def _refuse_if_busy(self, slot: str) -> None:
        station = parse_slot(slot).station
        if self.station_status(station) == "busy":
            raise SimError(f"station {station} is busy", code=ErrorCode.STATION_BUSY)

    def transfer(self, plate_id: str, source: str, destination: str) -> None:
        for slot in (source, destination):
            if slot not in self._slots:
                raise SimError(f"unknown slot {slot}")
        if self._slots[source] != plate_id:
            raise SimError(f"{plate_id} is not at {source}")
        if self._slots[destination] is not None:
            raise SimError(f"{destination} is occupied by {self._slots[destination]}")
        self._refuse_if_busy(source)
        self._refuse_if_busy(destination)
        if self._armed_drop is not None and self._armed_drop[0] == plate_id:
            _, fraction = self._armed_drop
            self._armed_drop = None
            if fraction > 0:  # fraction 0: the grasp never took, the plate stays in the source
                self._slots[source] = None
                self._off_slot[plate_id] = PlatePose(
                    fraction, 0.0, PLATE_FOOTPRINT_M[2] / 2, 0.0, 0.0, 0.0
                )
            landed = self.plate_slot(plate_id)
            raise SimError(
                f"{plate_id} landed at {landed or 'no slot'}, not in {destination}",
                code=ErrorCode.PLACEMENT_FAILED,
            )
        self._slots[source] = None
        self._slots[destination] = plate_id
        self._off_slot.pop(plate_id, None)

    def regrasp(self, plate_id: str, destination: str) -> None:
        if destination not in self._slots:
            raise SimError(f"unknown slot {destination}")
        if self._slots[destination] is not None:
            raise SimError(f"{destination} is occupied by {self._slots[destination]}")
        self._refuse_if_busy(destination)
        for slot, occupant in self._slots.items():
            if occupant == plate_id:
                self._slots[slot] = None
        self._slots[destination] = plate_id
        self._off_slot.pop(plate_id, None)

    def run_operation(self, op: str, plate_id: str, slot: str, params: dict[str, float]) -> None:
        if self._slots.get(slot) != plate_id:
            raise SimError(f"{plate_id} is not at {slot}")
        self._refuse_if_busy(slot)
        self.operations.append((op, plate_id, slot, dict(params)))

    def plate_slot(self, plate_id: str) -> str | None:
        return next((s for s, p in self._slots.items() if p == plate_id), None)

    def slot_occupant(self, slot: str) -> str | None:
        return self._slots.get(slot)

    def snapshot(self) -> dict[str, str | None]:
        return dict(self._slots)

    def station_status(self, station_id: str) -> StationStatus:
        return "busy" if self._busy_remaining.get(station_id, 0.0) > 0 else "idle"

    def wait(self, seconds: float) -> None:
        """The only place time passes: busy stations count down here."""
        for station in self._busy_remaining:
            self._busy_remaining[station] = max(0.0, self._busy_remaining[station] - seconds)

    def set_station_busy(self, station_id: str, seconds: float) -> None:
        self._busy_remaining[station_id] = seconds

    def read_barcode(self, slot: str) -> str | None:
        occupant = self._slots.get(slot)
        return self._barcodes.get(occupant) if occupant is not None else None

    def swap_plates(self, slot_a: str, slot_b: str) -> None:
        for slot in (slot_a, slot_b):
            if slot not in self._slots:
                raise SimError(f"unknown slot {slot}")
        self._slots[slot_a], self._slots[slot_b] = self._slots[slot_b], self._slots[slot_a]

    def plate_pose(self, plate_id: str) -> PlatePose | None:
        return self._off_slot.get(plate_id)

    def plate_support(self, plate_id: str) -> Support:
        return "supported"

    def arm_drop(self, plate_id: str, fraction: float) -> None:
        self._armed_drop = (plate_id, fraction)
`,D=`"""Four-layer plan validator: schema -> names -> dry run -> safety.

Stops at the first layer that finds problems; later layers are reported as skipped. The dry run
keeps going past a bad step so one pass reports every independent problem (D-13).
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import ValidationError

from labcell.actions import ACTIONS, check_safety
from labcell.base import StrictModel
from labcell.issues import ErrorCode, Issue
from labcell.plan import Plan
from labcell.world import World, WorldConfig, parse_slot

LAYERS = ("schema", "names", "dry run", "safety")
MAX_PLAN_BYTES = 1_000_000


class LayerResult(StrictModel):
    name: str
    status: Literal["passed", "failed", "skipped"]


class ValidationResult(StrictModel):
    layers: list[LayerResult]
    issues: list[Issue]
    plan: Plan | None

    @property
    def ok(self) -> bool:
        # Require every layer to have actually run and passed, not just "no issues listed", so
        # a hand-built ValidationResult(layers=[], issues=[], plan=...) does not count as valid.
        all_passed = [(layer.name, layer.status) for layer in self.layers] == [
            (name, "passed") for name in LAYERS
        ]
        return self.plan is not None and not self.issues and all_passed

    def failing_step_ids(self) -> set[int]:
        return {i.step_id for i in self.issues if i.step_id is not None}


def _schema_layer(source: str | bytes) -> tuple[Plan | None, list[Issue]]:
    size = len(source) if isinstance(source, bytes) else len(source.encode("utf-8"))
    if size > MAX_PLAN_BYTES:
        msg = f"plan is {size} bytes; limit is {MAX_PLAN_BYTES}"
        return None, [Issue(code=ErrorCode.PLAN_TOO_LARGE, step_id=None, message=msg)]
    # Raw file bytes are decoded here, so a file that is not UTF-8 is a rejection, not a crash.
    # "utf-8-sig" and removeprefix drop the byte-order mark Windows Notepad puts at the start.
    if isinstance(source, bytes):
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            msg = f"not valid JSON: the file is not UTF-8 text (bad byte at offset {exc.start})"
            return None, [Issue(code=ErrorCode.MALFORMED_JSON, step_id=None, message=msg)]
    else:
        text = source.removeprefix("\\ufeff")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        msg = f"not valid JSON (line {exc.lineno}, column {exc.colno}): {exc.msg}"
        return None, [Issue(code=ErrorCode.MALFORMED_JSON, step_id=None, message=msg)]
    except RecursionError:
        # json.loads raises RecursionError, not JSONDecodeError, on input like "[[[[..." nested
        # about 1000 deep. The size cap still allows far deeper nesting than that.
        msg = "not valid JSON: nested too deeply"
        return None, [Issue(code=ErrorCode.MALFORMED_JSON, step_id=None, message=msg)]
    try:
        plan = Plan.model_validate_json(text)
    except ValidationError as exc:
        issues = []
        for err in exc.errors():
            loc = tuple(err["loc"])
            step_id = None
            if len(loc) >= 2 and loc[0] == "steps" and isinstance(loc[1], int):
                try:
                    candidate = raw["steps"][loc[1]]["step_id"]
                    # bool is a subclass of int in Python; \`"step_id": true\` is not a step id.
                    is_id = isinstance(candidate, int) and not isinstance(candidate, bool)
                    step_id = candidate if is_id else None
                except (KeyError, IndexError, TypeError):
                    step_id = None
            dotted = ".".join(str(p) for p in loc) or "plan"
            issues.append(
                Issue(
                    code=ErrorCode.SCHEMA_INVALID,
                    step_id=step_id,
                    message=f"{dotted}: {err['msg']}",
                )
            )
        return None, issues
    ids = [s.step_id for s in plan.steps]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        return plan, [
            Issue(
                code=ErrorCode.DUPLICATE_STEP_ID,
                step_id=d,
                message=f"step_id {d} appears {ids.count(d)} times",
            )
            for d in dupes
        ]
    return plan, []


def _names_layer(plan: Plan, cfg: WorldConfig) -> list[Issue]:
    issues: list[Issue] = []
    for step in plan.steps:
        if cfg.plate(step.labware_id) is None:
            issues.append(
                Issue(
                    code=ErrorCode.UNKNOWN_LABWARE,
                    step_id=step.step_id,
                    message=f"step {step.step_id}: unknown labware {step.labware_id}",
                )
            )
        for field_name in ("source", "destination"):
            slot = getattr(step, field_name, None)
            if slot is None:
                continue
            try:
                ref = parse_slot(slot)
            except ValueError:
                issues.append(
                    Issue(
                        code=ErrorCode.UNKNOWN_SLOT,
                        step_id=step.step_id,
                        message=(
                            f"step {step.step_id}: {field_name} {slot!r} is not a slot "
                            "like 'hotel/1'"
                        ),
                    )
                )
                continue
            station = cfg.station(ref.station)
            if station is None:
                issues.append(
                    Issue(
                        code=ErrorCode.UNKNOWN_STATION,
                        step_id=step.step_id,
                        message=f"step {step.step_id}: unknown station {ref.station}",
                    )
                )
            elif ref.index > station.slots:
                issues.append(
                    Issue(
                        code=ErrorCode.UNKNOWN_SLOT,
                        step_id=step.step_id,
                        message=(
                            f"step {step.step_id}: {slot} does not exist; "
                            f"{ref.station} has {station.slots} slot(s)"
                        ),
                    )
                )
    return issues


def _dry_run_layer(plan: Plan, cfg: WorldConfig, state: World | None) -> list[Issue]:
    w = (state or World.from_config(cfg)).copy()
    issues: list[Issue] = []
    for step in plan.steps:
        errs = ACTIONS[step.action].check(w, step)
        issues.extend(errs)
        if not errs:  # only apply good steps, so one bad step does not cascade
            ACTIONS[step.action].apply(w, step)
    return issues


def _safety_layer(plan: Plan, cfg: WorldConfig) -> list[Issue]:
    return [issue for step in plan.steps for issue in check_safety(cfg, step)]


def validate(
    source: str | bytes | Plan, world_config: WorldConfig, state: World | None = None
) -> ValidationResult:
    """Check a plan given as a Plan, as JSON text, or as the raw bytes of a plan file."""
    text = source.model_dump_json() if isinstance(source, Plan) else source
    plan, issues = _schema_layer(text)
    statuses: dict[str, str] = {}
    all_issues: list[Issue] = []

    def run(name: str, found: list[Issue]) -> bool:
        statuses[name] = "failed" if found else "passed"
        all_issues.extend(found)
        return not found

    ok = run("schema", issues)
    layer_fns = (
        ("names", lambda: _names_layer(plan, world_config)),
        ("dry run", lambda: _dry_run_layer(plan, world_config, state)),
        ("safety", lambda: _safety_layer(plan, world_config)),
    )
    for name, fn in layer_fns:
        if ok:
            ok = run(name, fn())
        else:
            statuses[name] = "skipped"
    return ValidationResult(
        layers=[LayerResult(name=n, status=statuses[n]) for n in LAYERS],  # type: ignore[arg-type]
        issues=all_issues,
        plan=plan,
    )
`,O=`"""World model: the static lab layout (WorldConfig) and the mutable belief state (World)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple

import yaml
from pydantic import Field, ValidationError, model_validator

from labcell.base import StrictModel

if TYPE_CHECKING:
    from labcell.sim.base import SimBackend

# The default lab layout ships inside the package, so it is found after \`pip install .\` or
# \`uv tool install .\` too, not only from a source checkout.
DEFAULT_WORLD_PATH: Path = Path(__file__).resolve().parent / "data" / "world.yaml"


class SlotRef(NamedTuple):
    station: str
    index: int


# Plain ASCII digits with no leading zero. \`str.isdigit()\` is not enough: it accepts "01" and
# non-ASCII digits such as Arabic-Indic one (U+0661), which int() turns into 1. Then
# "incubator/01" would pass the names check but name no real slot, and the dry run would crash.
# Only the one canonical spelling of each slot is allowed.
_SLOT_NUMBER_RE = re.compile(r"[1-9][0-9]*")


def parse_slot(text: str) -> SlotRef:
    """Split "hotel/3" into ("hotel", 3). Raises ValueError for anything else."""
    station, sep, num = text.rpartition("/")
    if not sep or not station or not _SLOT_NUMBER_RE.fullmatch(num):
        raise ValueError(f"slot must look like '<station>/<number>' (number >= 1), got {text!r}")
    return SlotRef(station, int(num))


def format_slot(station: str, index: int) -> str:
    return f"{station}/{index}"


# Every number that becomes 3D geometry is bounded, so a hostile or typo'd world file cannot make
# PyBullet build an absurd scene. Radius allows values beyond the Panda's reach on purpose, so a
# test world can contain an unreachable station.
_Size = Annotated[float, Field(ge=0.02, le=0.6)]
_Unit = Annotated[float, Field(ge=0.0, le=1.0)]
_Offset = Annotated[float, Field(ge=-0.3, le=0.3)]


class StationLayout(StrictModel):
    """Where a station sits in the 3D scene. Used only by PyBulletSim; FakeSim ignores it."""

    # Polar angle around the arm base at the origin: 0 is straight ahead (+x), negative is -y.
    angle_deg: float = Field(ge=-90, le=90)
    radius_m: float = Field(ge=0.2, le=1.5)
    size_m: tuple[_Size, _Size, _Size]  # full extents: radial, tangential, height
    color: tuple[_Unit, _Unit, _Unit]
    # Slot centers as (radial, tangential) offsets from the block center, in the station frame.
    slot_offsets_m: list[tuple[_Offset, _Offset]] = Field(max_length=16)
    # Which side of the block its name goes on in the dashboard camera view. A leader line runs
    # from the name to a pin on the block. Pick sides so no line crosses another block or the
    # space the arm works in (above a block on screen is where the gripper comes down).
    label_side: Literal["left", "right", "above", "below"] = "below"


class StationConfig(StrictModel):
    id: str
    kind: Literal["plate_hotel", "liquid_handler", "incubator", "plate_reader"]
    slots: int = Field(ge=1, le=16)
    layout: StationLayout | None = None


class PlateConfig(StrictModel):
    id: str
    type: str
    barcode: str
    home: str


class WorldConfigError(Exception):
    pass


class PlatePose(NamedTuple):
    """A plate's measured pose: position in metres, orientation in radians."""

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


# SBS microplate (radial length, tangential width, height). The plate yaw equals the station
# angle, so the footprint is axis-aligned in the station frame and slot checks stay simple.
PLATE_FOOTPRINT_M = (0.12776, 0.08548, 0.0144)
# The Panda base and lower links; station blocks must start outside this radius.
ARM_KEEP_OUT_RADIUS_M = 0.20


def layout_issues(config: WorldConfig) -> list[str]:
    """Human-readable layout problems (empty list when the layout is fine). Pure geometry."""
    plate_r, plate_t, _ = PLATE_FOOTPRINT_M
    issues: list[str] = []
    placed = [(st, st.layout) for st in config.stations if st.layout is not None]
    for st, lay in placed:
        size_r, size_t, _ = lay.size_m
        for i, (dr, dt) in enumerate(lay.slot_offsets_m, start=1):
            if abs(dr) + plate_r / 2 > size_r / 2 or abs(dt) + plate_t / 2 > size_t / 2:
                issues.append(
                    f"station {st.id}: slot {i} hangs off its block "
                    f"(rule: a plate must fit inside the station block)"
                )
        for i, (r1, t1) in enumerate(lay.slot_offsets_m, start=1):
            for j, (r2, t2) in enumerate(lay.slot_offsets_m[i:], start=i + 1):
                if abs(r1 - r2) < plate_r and abs(t1 - t2) < plate_t:
                    issues.append(
                        f"station {st.id}: slots {i} and {j} overlap "
                        f"(rule: plates in one station must not overlap)"
                    )
        half_diag = math.hypot(size_r / 2, size_t / 2)
        if lay.radius_m - half_diag < ARM_KEEP_OUT_RADIUS_M:
            issues.append(
                f"station {st.id}: block is inside the arm keep-out radius "
                f"{ARM_KEEP_OUT_RADIUS_M} m (rule: blocks must start outside the arm base zone)"
            )
    # Conservative circle test: each block is replaced by the circle through its corners, so
    # blocks that only nearly touch are refused too. The shipped world passes it.
    for a, (st_a, lay_a) in enumerate(placed):
        for st_b, lay_b in placed[a + 1 :]:
            ang_a, ang_b = math.radians(lay_a.angle_deg), math.radians(lay_b.angle_deg)
            dist = math.hypot(
                lay_a.radius_m * math.cos(ang_a) - lay_b.radius_m * math.cos(ang_b),
                lay_a.radius_m * math.sin(ang_a) - lay_b.radius_m * math.sin(ang_b),
            )
            reach = math.hypot(lay_a.size_m[0] / 2, lay_a.size_m[1] / 2) + math.hypot(
                lay_b.size_m[0] / 2, lay_b.size_m[1] / 2
            )
            if dist < reach:
                issues.append(
                    f"station {st_a.id} and station {st_b.id}: blocks overlap "
                    f"(rule: station blocks must not overlap)"
                )
    return issues


class WorldConfig(StrictModel):
    stations: list[StationConfig] = Field(max_length=12)
    plates: list[PlateConfig] = Field(max_length=32)

    @property
    def has_layout(self) -> bool:
        return all(s.layout is not None for s in self.stations)

    def station(self, station_id: str) -> StationConfig | None:
        return next((s for s in self.stations if s.id == station_id), None)

    def plate(self, plate_id: str) -> PlateConfig | None:
        return next((p for p in self.plates if p.id == plate_id), None)

    def slot_exists(self, slot: str) -> bool:
        try:
            ref = parse_slot(slot)
        except ValueError:
            return False
        st = self.station(ref.station)
        return st is not None and ref.index <= st.slots

    def slots_of(self, station_id: str) -> list[str]:
        st = self.station(station_id)
        if st is None:
            return []
        return [format_slot(station_id, i) for i in range(1, st.slots + 1)]

    def station_ids_of_kind(self, kind: str) -> list[str]:
        return [s.id for s in self.stations if s.kind == kind]

    @model_validator(mode="after")
    def _check_consistency(self) -> WorldConfig:
        def dupes(values: list[str]) -> list[str]:
            return sorted({v for v in values if values.count(v) > 1})

        for label, values in (
            ("station id", [s.id for s in self.stations]),
            ("plate id", [p.id for p in self.plates]),
            ("barcode", [p.barcode for p in self.plates]),
            ("home slot", [p.home for p in self.plates]),
        ):
            if d := dupes(values):
                raise ValueError(f"duplicate {label}: {', '.join(d)}")
        for st in self.stations:
            if st.layout is not None and len(st.layout.slot_offsets_m) != st.slots:
                raise ValueError(
                    f"station {st.id}: slot_offsets_m has {len(st.layout.slot_offsets_m)} "
                    f"entries, slots is {st.slots}"
                )
        given = [st.layout is not None for st in self.stations]
        if any(given) and not all(given):
            raise ValueError("3D layout must be given for all stations or none")
        if given and all(given) and (problems := layout_issues(self)):
            raise ValueError("; ".join(problems))
        for p in self.plates:
            if not self.slot_exists(p.home):
                raise ValueError(f"plate {p.id} has home slot {p.home}, which does not exist")
        return self


def load_world(path: Path = DEFAULT_WORLD_PATH) -> WorldConfig:
    """Read a world YAML file. Uses safe_load only, so YAML tags can never run code."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return WorldConfig.model_validate(raw)
    # UnicodeDecodeError (a file that is not UTF-8) is a ValueError, not an OSError, so it is
    # listed on its own. Every way the file can be bad becomes one WorldConfigError (exit 2).
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise WorldConfigError(f"{path}: {exc}") from exc


@dataclass
class World:
    """Mutable belief state: which plate is in which slot."""

    config: WorldConfig
    _occupant: dict[str, str | None] = field(default_factory=dict)
    _location: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: WorldConfig) -> World:
        w = cls(cfg)
        for st in cfg.stations:
            for slot in cfg.slots_of(st.id):
                w._occupant[slot] = None
        for p in cfg.plates:
            w._occupant[p.home] = p.id
            w._location[p.id] = p.home
        return w

    def copy(self) -> World:
        return World(self.config, dict(self._occupant), dict(self._location))

    def occupant(self, slot: str) -> str | None:
        return self._occupant.get(slot)

    def location(self, plate_id: str) -> str | None:
        return self._location.get(plate_id)

    def move_plate(self, plate_id: str, destination: str) -> None:
        if destination not in self._occupant:
            raise ValueError(f"unknown slot {destination}")
        other = self._occupant[destination]
        if other is not None:  # same rule as FakeSim.transfer, including a move onto itself
            raise ValueError(f"{destination} already holds {other}")
        current = self._location.get(plate_id)
        if current is not None:
            self._occupant[current] = None
        self._occupant[destination] = plate_id
        self._location[plate_id] = destination

    def resync_from_observation(self, sim: SimBackend) -> dict[str, tuple[str | None, str | None]]:
        """Rebuild belief from barcode scans of every slot. Only observations update belief.

        A plate no scan finds gets location None (off-slot). Returns {slot: (before, after)}
        for every slot whose occupant changed.
        """
        by_barcode = {p.barcode: p.id for p in self.config.plates}
        before = dict(self._occupant)
        self._occupant = {}
        self._location = {}
        for st in self.config.stations:
            for slot in self.config.slots_of(st.id):
                barcode = sim.read_barcode(slot)
                plate = by_barcode.get(barcode) if barcode is not None else None
                self._occupant[slot] = plate
                if plate is not None:
                    self._location[plate] = slot
        return {
            slot: (before.get(slot), after)
            for slot, after in self._occupant.items()
            if before.get(slot) != after
        }

    def free_slots(self, station_id: str) -> list[str]:
        return [s for s in self.config.slots_of(station_id) if self._occupant.get(s) is None]

    def snapshot(self) -> dict[str, str | None]:
        return dict(self._occupant)
`;const k=`https://cdn.jsdelivr.net/pyodide/v314.0.8/full/`,A=[`mdurl==0.1.2`,`markdown-it-py==4.3.0`,`pygments==2.21.0`,`rich==15.0.0`],j=/* #__PURE__ */ Object.assign({"../../src/labcell/__init__.py":e,"../../src/labcell/actions.py":t,"../../src/labcell/base.py":n,"../../src/labcell/browser.py":r,"../../src/labcell/cell.py":i,"../../src/labcell/data/world.yaml":a,"../../src/labcell/events.py":o,"../../src/labcell/executor.py":s,"../../src/labcell/exitcodes.py":c,"../../src/labcell/faults.py":l,"../../src/labcell/history.py":u,"../../src/labcell/issues.py":d,"../../src/labcell/monitor.py":f,"../../src/labcell/plan.py":p,"../../src/labcell/planners/__init__.py":m,"../../src/labcell/planners/base.py":h,"../../src/labcell/planners/pricing.py":g,"../../src/labcell/planners/rule_based.py":_,"../../src/labcell/planners/unsafe.py":v,"../../src/labcell/planners/wording.py":y,"../../src/labcell/recovery.py":b,"../../src/labcell/render.py":x,"../../src/labcell/repair.py":S,"../../src/labcell/rng.py":C,"../../src/labcell/sim/__init__.py":w,"../../src/labcell/sim/base.py":T,"../../src/labcell/sim/fake.py":E,"../../src/labcell/validator.py":D,"../../src/labcell/world.py":O}),M=e=>self.postMessage(e);async function N(){let{loadPyodide:e}=await import(
/* @vite-ignore */
`${k}pyodide.mjs`),t=await e({indexURL:k});await t.loadPackage([`micropip`,`pydantic`,`pyyaml`,`numpy`],{messageCallback:()=>{}}),await t.pyimport(`micropip`).install(A,{deps:!1});for(let[e,n]of Object.entries(j)){let r=`/lab/${e.replace(`../../src/`,``)}`;t.FS.mkdirTree(r.slice(0,r.lastIndexOf(`/`))),t.FS.writeFile(r,n)}return t.runPython(`import sys; sys.path.insert(0, '/lab')`),t.pyimport(`labcell.browser`).run_request}const P=N();P.then(()=>M({kind:`ready`}),e=>M({kind:`load_failed`,message:String(e)})),self.onmessage=async({data:e})=>{let t;try{t=await P}catch{return}try{let n=JSON.parse(t(e.request,e.unsafe?`random`:void 0,e.trouble));M({kind:`events`,id:e.id,events:n})}catch(t){M({kind:`run_failed`,id:e.id,message:String(t)})}};