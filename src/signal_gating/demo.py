"""Installed, deterministic proof of Signal Gating's alert-routing value."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass

from signal_gating.core import Agent, Gate, Mesh, Signal


class IncidentAlert(Signal):
    """Alert used by the deterministic incident-triage fixture."""

    service: str
    fingerprint: str
    summary: str


@dataclass(frozen=True, slots=True)
class AlertDecision:
    """What the gates did with one alert, read back from the trace."""

    alert: IncidentAlert
    admitted: bool
    gate: str | None = None

    def render(self) -> str:
        """Render one fixed-width line: verdict, priority, service, fingerprint, gate."""
        verdict = "admit" if self.admitted else "drop"
        line = (
            f"{verdict:<5} p{self.alert.priority}  {self.alert.service:<9} "
            f"{self.alert.fingerprint:<15}"
        )
        return f"{line}  {self.gate}" if self.gate else line.rstrip()


@dataclass(frozen=True, slots=True)
class TriageResult:
    """Measured outcomes from one incident-triage run."""

    total_alerts: int
    admitted_alerts: int
    priority_drops: int
    duplicate_drops: int
    unique_critical_incidents: int
    critical_incidents_preserved: int
    decisions: tuple[AlertDecision, ...] = ()

    @property
    def handler_load_reduction_percent(self) -> float:
        """Return the percentage of alerts kept away from the handler."""
        return round((1 - self.admitted_alerts / self.total_alerts) * 100, 1)

    @property
    def preserved_all_critical_incidents(self) -> bool:
        """Return whether every unique critical fingerprint was admitted."""
        return self.critical_incidents_preserved == self.unique_critical_incidents

    @property
    def matches_expected_fixture(self) -> bool:
        """Return whether the deterministic proof produced every expected metric."""
        return (
            self.total_alerts,
            self.admitted_alerts,
            self.priority_drops,
            self.duplicate_drops,
            self.unique_critical_incidents,
            self.critical_incidents_preserved,
        ) == (12, 3, 6, 3, 3, 3)


def incident_stream() -> tuple[IncidentAlert, ...]:
    """Return a deterministic mix of low-priority noise and repeated incidents."""
    low_priority = tuple(
        IncidentAlert(
            service="checkout",
            fingerprint=f"informational-{index}",
            summary=f"Informational event {index}",
            priority=2,
        )
        for index in range(6)
    )
    critical = tuple(
        IncidentAlert(
            service=service,
            fingerprint=fingerprint,
            summary=summary,
            priority=9,
        )
        for service, fingerprint, summary in (
            ("checkout", "payments-down", "Payment authorization is failing"),
            ("identity", "login-errors", "Login error rate is elevated"),
            ("orders", "queue-stalled", "Order queue is not draining"),
        )
    )
    repeated_critical = tuple(alert.evolve() for alert in critical)
    return low_priority + critical + repeated_critical


async def run_scenario() -> TriageResult:
    """Run the fixture through real SDK gates and return measured outcomes."""
    alerts = incident_stream()
    admitted: list[IncidentAlert] = []
    worker = Agent(
        "incident-triage",
        gates=[Gate.by_priority(7), Gate.deduplicate(window=60)],
    )

    @worker.on(IncidentAlert)
    async def record_admitted(alert: IncidentAlert) -> None:
        admitted.append(alert)

    mesh = Mesh([worker])
    async with mesh:
        for alert in alerts:
            await mesh.inject(worker, alert)

    spans = mesh.tracer.get_agent_spans(worker.name)
    priority_drops = sum(
        span.gate == "priority_filter" and span.action == "rejected" for span in spans
    )
    duplicate_drops = sum(
        span.gate == "dedup" and span.action == "rejected" for span in spans
    )
    critical_fingerprints = {alert.fingerprint for alert in alerts if alert.priority >= 7}
    admitted_fingerprints = {alert.fingerprint for alert in admitted}
    admitted_ids = {alert.id for alert in admitted}
    rejecting_gate = {span.signal_id: span.gate for span in spans if span.action == "rejected"}
    decisions = tuple(
        AlertDecision(
            alert=alert,
            admitted=alert.id in admitted_ids,
            gate=rejecting_gate.get(alert.id),
        )
        for alert in alerts
    )

    return TriageResult(
        total_alerts=len(alerts),
        admitted_alerts=len(admitted),
        priority_drops=priority_drops,
        duplicate_drops=duplicate_drops,
        unique_critical_incidents=len(critical_fingerprints),
        critical_incidents_preserved=len(critical_fingerprints & admitted_fingerprints),
        decisions=decisions,
    )


GATES = "by_priority(7) >> deduplicate(60s)"


def format_decisions(result: TriageResult) -> str:
    """Render one line per alert, in arrival order, with the gate that dropped it."""
    header = f"{result.total_alerts} alerts -> incident-triage, gates: {GATES}"
    return "\n".join((header, *(decision.render() for decision in result.decisions)))


def format_result(result: TriageResult) -> str:
    """Render stable, line-oriented metrics for humans and scripts."""
    return "\n".join(
        (
            f"signals_in={result.total_alerts}",
            f"signals_admitted={result.admitted_alerts}",
            f"handler_load_reduction={result.handler_load_reduction_percent:.1f}%",
            f"priority_drops={result.priority_drops}",
            f"duplicate_drops={result.duplicate_drops}",
            "critical_incidents_preserved="
            f"{result.critical_incidents_preserved}/{result.unique_critical_incidents}",
        )
    )


def main() -> int:
    """Run and print the incident-triage proof."""
    result = asyncio.run(run_scenario())
    print(format_decisions(result))
    print()
    print(format_result(result))
    if result.matches_expected_fixture:
        print("result=PASS")
        return 0
    print("result=FAIL", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
