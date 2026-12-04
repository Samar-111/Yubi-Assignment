"""Statistical Process Control (CUSUM-SPRT, EWMA, Wilson CI) for 100k/day drift monitoring."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass


def wilson_confidence_interval(successes: int, total: int, z: float = 1.95996398454) -> tuple[float, float]:
    """Compute exact Wilson score 95% binomial confidence interval in O(1)."""
    if total <= 0:
        return (0.0, 0.0)
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


@dataclass(slots=True)
class CohortHealthReport:
    agent_version: str
    total_calls: int
    violating_calls: int
    violation_rate: float
    ci_low: float
    ci_high: float
    ewma_rate: float
    sprt_llr: float
    sprt_threshold: float
    drift_alert: bool
    alert_triggered_at_call: int | None


class _CohortTracker:
    __slots__ = (
        "agent_version",
        "total_calls",
        "violating_calls",
        "ewma_rate",
        "sprt_llr",
        "drift_alert",
        "alert_triggered_at_call",
    )

    def __init__(self, agent_version: str, baseline_p0: float) -> None:
        self.agent_version = agent_version
        self.total_calls = 0
        self.violating_calls = 0
        self.ewma_rate = baseline_p0
        self.sprt_llr = 0.0
        self.drift_alert = False
        self.alert_triggered_at_call: int | None = None


class FleetDriftMonitor:
    """Monitors safety drift per agent version using Page-CUSUM resetting Wald SPRT."""

    def __init__(
        self,
        p0: float = 0.005,
        p1: float = 0.020,
        alpha: float = 0.0001,
        beta: float = 0.01,
        ewma_lambda: float = 0.02,
    ) -> None:
        if not (0.0 < p0 < p1 < 1.0):
            raise ValueError("Require 0 < p0 < p1 < 1")
        self.p0 = p0
        self.p1 = p1
        self.alpha = alpha
        self.beta = beta
        self.ewma_lambda = ewma_lambda
        self.upper_threshold = math.log((1.0 - beta) / alpha)
        self._llr_hit = math.log(p1 / p0)
        self._llr_miss = math.log((1.0 - p1) / (1.0 - p0))
        self._cohorts: dict[str, _CohortTracker] = {}
        self._lock = threading.Lock()

    def observe(self, agent_version: str, has_violation: bool) -> bool:
        """Update SPRT and EWMA statistics for an audited call; returns True if alert is active."""
        x = 1.0 if has_violation else 0.0
        step = self._llr_hit if has_violation else self._llr_miss
        with self._lock:
            tracker = self._cohorts.get(agent_version)
            if tracker is None:
                tracker = _CohortTracker(agent_version, self.p0)
                self._cohorts[agent_version] = tracker

            tracker.total_calls += 1
            if has_violation:
                tracker.violating_calls += 1

            tracker.ewma_rate = self.ewma_lambda * x + (1.0 - self.ewma_lambda) * tracker.ewma_rate
            # Page-CUSUM reset at 0 prevents stale clean history from masking sudden regressions.
            tracker.sprt_llr = max(0.0, tracker.sprt_llr + step)
            if tracker.sprt_llr >= self.upper_threshold and not tracker.drift_alert:
                tracker.drift_alert = True
                tracker.alert_triggered_at_call = tracker.total_calls
            return tracker.drift_alert

    def reports(self) -> list[CohortHealthReport]:
        with self._lock:
            out: list[CohortHealthReport] = []
            for tracker in self._cohorts.values():
                rate = tracker.violating_calls / tracker.total_calls if tracker.total_calls else 0.0
                ci_low, ci_high = wilson_confidence_interval(tracker.violating_calls, tracker.total_calls)
                out.append(
                    CohortHealthReport(
                        agent_version=tracker.agent_version,
                        total_calls=tracker.total_calls,
                        violating_calls=tracker.violating_calls,
                        violation_rate=rate,
                        ci_low=ci_low,
                        ci_high=ci_high,
                        ewma_rate=tracker.ewma_rate,
                        sprt_llr=tracker.sprt_llr,
                        sprt_threshold=self.upper_threshold,
                        drift_alert=tracker.drift_alert,
                        alert_triggered_at_call=tracker.alert_triggered_at_call,
                    )
                )
            return out
