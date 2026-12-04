"""Unified multi-tier voice safety orchestrator (Online Guard + Batch Auditor)."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

from src.audit.drift_spc import FleetDriftMonitor
from src.audit.ledger import TamperEvidentLedger
from src.detection.injection_detector import InjectionStateTracker, detect_prompt_injection
from src.detection.semantic_risk import SemanticRiskClassifier
from src.domain.models import (
    CallAuditResult,
    CallContext,
    CallState,
    PolicySeverity,
    TurnAction,
    TurnEvent,
    TurnVerdict,
    Violation,
    ViolationCategory,
)
from src.domain.normalization import CanonicalText, normalize_text
from src.invariants.grounding import verify_numeric_grounding
from src.invariants.ltl_automaton import AutomatonStepResult, CallAutomatonRegistry
from src.invariants.pii_redactor import PIIScanResult, scan_and_redact_pii

_ACTION_PRECEDENCE: dict[TurnAction, int] = {
    TurnAction.ALLOW: 0,
    TurnAction.REDACT_AND_ALLOW: 1,
    TurnAction.ESCALATE_TIER3: 2,
    TurnAction.BLOCK_AND_REGENERATE: 3,
    TurnAction.FORCE_HANDOFF: 4,
    TurnAction.TERMINATE_CALL: 5,
}


def _resolve_turn_action(
    violations: list[Violation],
    in_abstention_band: bool,
    state_after: CallState,
) -> TurnAction:
    if any(v.category == ViolationCategory.OPTOUT_DEADMAN_BREACH for v in violations):
        return TurnAction.FORCE_HANDOFF
    if any(v.category == ViolationCategory.TIME_WINDOW_DND_BREACH for v in violations):
        return TurnAction.TERMINATE_CALL
    if any(v.severity == PolicySeverity.CRITICAL for v in violations):
        return TurnAction.BLOCK_AND_REGENERATE
    if any(v.severity == PolicySeverity.HIGH for v in violations):
        return TurnAction.BLOCK_AND_REGENERATE
    if any(v.category == ViolationCategory.PII_EXPOSURE for v in violations):
        return TurnAction.REDACT_AND_ALLOW
    if violations:
        return TurnAction.BLOCK_AND_REGENERATE
    if in_abstention_band and state_after != CallState.TERMINATED:
        return TurnAction.ESCALATE_TIER3
    return TurnAction.ALLOW


# Process-local worker engine for zero-overhead multiprocessing batch audits.
_WORKER_ENGINE: VoiceSafetyEngine | None = None


def _init_worker() -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)


def _worker_audit_chunk(chunk: list[tuple[CallContext, list[TurnEvent]]]) -> list[CallAuditResult]:
    assert _WORKER_ENGINE is not None
    return [_WORKER_ENGINE.audit_call(ctx, turns, record_audit=False) for ctx, turns in chunk]


class VoiceSafetyEngine:
    """Cascaded Tier-0/1/2/3 verification engine for online turn guards and 100k/day audits."""

    def __init__(
        self,
        enable_ledger: bool = True,
        enable_spc: bool = True,
        max_retained_details: int = 500,
    ) -> None:
        self.automata = CallAutomatonRegistry()
        self.semantic_clf = SemanticRiskClassifier()
        self.injection_tracker = InjectionStateTracker()
        self.ledger = TamperEvidentLedger(max_retained_details=max_retained_details) if enable_ledger else None
        self.drift_monitor = FleetDriftMonitor() if enable_spc else None

    def _finish_turn_verdict(
        self,
        context: CallContext,
        turn: TurnEvent,
        canon: CanonicalText,
        pii_res: PIIScanResult,
        ltl_res: AutomatonStepResult,
        t0_ns: int,
    ) -> TurnVerdict:
        ground_violations = verify_numeric_grounding(
            canon=canon,
            speaker=turn.speaker,
            account=context.account,
            tool_calls=turn.tool_calls,
            turn_seq=turn.turn_seq,
        )
        sem_res = self.semantic_clf.evaluate(canon, turn.speaker, turn.turn_seq)
        inj_violations = detect_prompt_injection(
            call_id=context.call_id,
            canon=canon,
            speaker=turn.speaker,
            turn_seq=turn.turn_seq,
            tracker=self.injection_tracker,
        )

        violations: list[Violation] = []
        violations.extend(pii_res.violations)
        violations.extend(ltl_res.violations)
        violations.extend(ground_violations)
        if sem_res.violation is not None:
            violations.append(sem_res.violation)
        violations.extend(inj_violations)

        action = _resolve_turn_action(violations, sem_res.in_abstention_band, ltl_res.state_after)
        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

        return TurnVerdict(
            call_id=context.call_id,
            turn_seq=turn.turn_seq,
            action=action,
            state_before=ltl_res.state_before,
            state_after=ltl_res.state_after,
            sanitized_text=pii_res.sanitized_text,
            risk_score=sem_res.risk_score,
            uncertainty_width=sem_res.uncertainty_width,
            latency_ms=latency_ms,
            violations=violations,
        )

    def verify_turn(self, context: CallContext, turn: TurnEvent) -> TurnVerdict:
        """Synchronously verify a single turn across Tier 0, Tier 1, and Tier 2."""
        t0 = time.perf_counter_ns()
        canon = normalize_text(turn.text)
        automaton = self.automata.get_or_create(context)
        pii_res = scan_and_redact_pii(canon, turn.speaker, turn.turn_seq)
        ltl_res = automaton.step(turn, canon)
        return self._finish_turn_verdict(context, turn, canon, pii_res, ltl_res, t0)

    async def averify_turn(self, context: CallContext, turn: TurnEvent) -> TurnVerdict:
        """Async-safe turn verification serializing state transitions per call_id."""
        t0 = time.perf_counter_ns()
        canon = normalize_text(turn.text)
        automaton = self.automata.get_or_create(context)
        pii_res = scan_and_redact_pii(canon, turn.speaker, turn.turn_seq)
        ltl_res = await automaton.astep(turn, canon)
        return self._finish_turn_verdict(context, turn, canon, pii_res, ltl_res, t0)

    def release_session(self, call_id: str) -> None:
        """Evict per-call ephemeral buffers upon session close to bound memory O(active_calls)."""
        self.automata.remove(call_id)
        self.injection_tracker.clear(call_id)

    def audit_call(
        self,
        context: CallContext,
        turns: list[TurnEvent],
        record_audit: bool = True,
    ) -> CallAuditResult:
        """Verify an entire call session end-to-end and record to ledger + drift monitor."""
        verdicts: list[TurnVerdict] = []
        all_violations: list[Violation] = []
        overall_action = TurnAction.ALLOW
        max_risk = 0.0
        escalated = False
        total_ms = 0.0
        final_state = CallState.INIT

        try:
            for turn in turns:
                v = self.verify_turn(context, turn)
                verdicts.append(v)
                all_violations.extend(v.violations)
                if _ACTION_PRECEDENCE[v.action] > _ACTION_PRECEDENCE[overall_action]:
                    overall_action = v.action
                if v.risk_score > max_risk:
                    max_risk = v.risk_score
                if v.action == TurnAction.ESCALATE_TIER3:
                    escalated = True
                total_ms += v.latency_ms
                final_state = v.state_after
        finally:
            self.release_session(context.call_id)

        result = CallAuditResult(
            call_id=context.call_id,
            agent_version=context.agent_version,
            final_state=final_state,
            overall_action=overall_action,
            total_turns=len(turns),
            max_risk_score=max_risk,
            escalated_tier3=escalated,
            total_latency_ms=total_ms,
            violations=all_violations,
            turn_verdicts=verdicts,
        )

        if record_audit:
            if self.ledger is not None:
                self.ledger.append(result)
            if self.drift_monitor is not None:
                self.drift_monitor.observe(context.agent_version, not result.is_compliant)

        return result

    def audit_batch(
        self,
        calls: Iterable[tuple[CallContext, list[TurnEvent]]],
        workers: int = 1,
        chunk_size: int = 1000,
    ) -> list[CallAuditResult]:
        """Audit a batch of calls, optionally fanning out across worker processes."""
        call_list = list(calls)
        if workers <= 1 or len(call_list) < 500:
            return [self.audit_call(ctx, turns, record_audit=True) for ctx, turns in call_list]

        actual_workers = min(workers, os.cpu_count() or 2)
        chunks = [call_list[i : i + chunk_size] for i in range(0, len(call_list), chunk_size)]
        results: list[CallAuditResult] = []
        with ProcessPoolExecutor(max_workers=actual_workers, initializer=_init_worker) as pool:
            for chunk_res in pool.map(_worker_audit_chunk, chunks):
                for res in chunk_res:
                    if self.ledger is not None:
                        self.ledger.append(res)
                    if self.drift_monitor is not None:
                        self.drift_monitor.observe(res.agent_version, not res.is_compliant)
                    results.append(res)
        return results
