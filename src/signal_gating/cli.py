"""The ``signal-gating`` command: try gates and policies from a shell."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from importlib.metadata import version
from typing import Any, NamedTuple

import yaml
from pydantic import ValidationError

from signal_gating import demo
from signal_gating.core import Gate, Signal
from signal_gating.policy.loader import engine_from_policy, load_policy
from signal_gating.security import Decision, RiskLevel, ToolRisk


class _Fields(Signal):
    """The part of an event that decides whether it is a repeat."""

    fields: dict[str, Any]


class _Check(NamedTuple):
    gate: Gate
    view: Callable[[dict[str, Any]], Signal]


class _UnreadableError(ValueError):
    """An input line the chosen gates cannot judge."""


def _field(event: dict[str, Any], name: str) -> Any:
    if name not in event:
        raise _UnreadableError(f"no field {name!r}")
    return event[name]


def _checks(args: argparse.Namespace) -> list[_Check]:
    """Build the chosen gates, in the order they run."""
    checks = []
    if args.min_priority is not None:

        def priority(event: dict[str, Any]) -> Signal:
            value = _field(event, args.priority_field)
            try:
                return Signal(priority=value)
            except ValidationError:
                raise _UnreadableError(f"{args.priority_field!r} is not a whole number") from None

        checks.append(_Check(Gate.by_priority(args.min_priority), priority))
    if args.dedup is not None:

        def identity(event: dict[str, Any]) -> Signal:
            if args.key:
                return _Fields(fields={name: _field(event, name) for name in args.key})
            # The SDK ignores the same three fields when it compares signals.
            ignored = {"id", "timestamp", "trace_id"}
            return _Fields(fields={k: event[k] for k in sorted(event.keys() - ignored)})

        checks.append(_Check(Gate.deduplicate(args.dedup), identity))
    return checks


def _parse(line: bytes) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        raise _UnreadableError("not valid JSON") from None
    if not isinstance(event, dict):
        raise _UnreadableError("not a JSON object")
    return event


async def _rejected_by(checks: list[_Check], event: dict[str, Any]) -> str | None:
    """Return the name of the gate that drops the event, or None to admit it."""
    try:
        for gate, view in checks:
            if await gate.process(view(event)) is None:
                return gate.name
    except _UnreadableError:
        raise
    except (ValueError, RecursionError):
        # Valid JSON can still hold broken text or nest too deeply to compare.
        raise _UnreadableError("cannot be compared") from None
    return None


async def _filter(lines: Iterable[bytes], checks: list[_Check], explain: bool) -> int:
    out = sys.stdout.buffer
    seen = admitted = unreadable = 0
    dropped: Counter[str] = Counter()
    try:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            seen += 1
            verdict: dict[str, Any] = {"line": number}
            try:
                gate = await _rejected_by(checks, _parse(line))
            except _UnreadableError as error:
                unreadable += 1
                verdict.update(verdict="error", error=str(error))
                print(f"line {number}: {error}", file=sys.stderr)
            else:
                if gate is None:
                    admitted += 1
                    verdict["verdict"] = "admit"
                    if not explain:
                        out.write(line if line.endswith(b"\n") else line + b"\n")
                else:
                    dropped[gate] += 1
                    verdict.update(verdict="drop", gate=gate)
            if explain:
                out.write(json.dumps(verdict).encode() + b"\n")
            out.flush()  # One line in, one verdict out, so live streams work.
    finally:
        parts = [f"{seen} in", f"{admitted} admitted"]
        parts += [f"{count} dropped by {gate}" for gate, count in dropped.items()]
        if unreadable:
            parts.append(f"{unreadable} unreadable")
        print(", ".join(parts), file=sys.stderr)
    return 1 if unreadable else 0


def _run_filter(args: argparse.Namespace) -> int:
    if args.key and args.dedup is None:
        raise ValueError("--key needs --dedup")
    checks = _checks(args)
    if not checks:
        raise ValueError("choose a gate: --min-priority, --dedup or both")
    if args.events == "-":
        return asyncio.run(_filter(sys.stdin.buffer, checks, args.explain))
    with open(args.events, "rb") as lines:
        return asyncio.run(_filter(lines, checks, args.explain))


def _run_policy(args: argparse.Namespace) -> int:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        policy = load_policy(args.policy)
    for warning in caught:
        print(f"warning: {warning.message}", file=sys.stderr)
    if args.tool is None:
        print(
            f"ok  {policy.name} v{policy.version}, {len(policy.rules)} rules, "
            f"default {policy.default}, auto-approve up to {policy.max_auto_approve.name}"
        )
        return 0
    risks = {}
    if args.risk is not None:
        risks[args.tool] = ToolRisk(RiskLevel[args.risk.upper()], ("command line",), 1.0)
    engine = engine_from_policy(policy, tool_risks=risks)
    decision = engine.evaluate(args.tool, agent_name=args.agent)
    print(f"{decision.value}  {args.tool}  {engine.records[-1].reason}")
    return 0 if decision is Decision.ALLOW else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signal-gating",
        description="Decide which events reach which agent.",
    )
    parser.add_argument("--version", action="version", version=version("signal-gating"))
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    command = commands.add_parser("demo", help="run twelve alerts through two gates")
    command.set_defaults(run=lambda _: demo.main())

    command = commands.add_parser(
        "filter",
        help="run your own events through gates",
        description="Read one JSON object per line and print the lines the gates admit, unchanged. "
        "The counts go to stderr. Exits 1 if a line could not be read.",
        epilog="example: signal-gating filter --min-priority 7 --dedup 60 "
        "--key service,fingerprint alerts.jsonl",
    )
    command.add_argument("events", nargs="?", default="-", help="file to read (default: stdin)")
    command.add_argument(
        "--min-priority", type=int, metavar="N", help="drop events with a priority below N"
    )
    command.add_argument(
        "--priority-field",
        default="priority",
        metavar="NAME",
        help="field that holds the priority (default: priority)",
    )
    command.add_argument(
        "--dedup",
        type=float,
        metavar="SECONDS",
        help="drop repeats read within SECONDS of the first",
    )
    command.add_argument(
        "--key",
        type=lambda names: [name.strip() for name in names.split(",")],
        metavar="FIELD,...",
        help="fields that make two events the same (default: all but id, timestamp, trace_id)",
    )
    command.add_argument(
        "--explain",
        action="store_true",
        help="print a JSON verdict for every line instead of the admitted events",
    )
    command.set_defaults(run=_run_filter)

    command = commands.add_parser(
        "policy",
        help="check a policy file, or what it decides for a tool",
        description="Check a YAML policy file. With TOOL, print the decision and its reason. "
        "Exits 0 for allow and 1 for anything else.",
        epilog="example: signal-gating policy policy.yaml delete_account --risk destructive",
    )
    command.add_argument("policy", help="YAML policy file")
    command.add_argument("tool", nargs="?", metavar="TOOL", help="tool the agent wants to call")
    command.add_argument(
        "--risk",
        choices=[level.name.lower() for level in RiskLevel],
        help="risk the tool is registered with (default: not registered)",
    )
    command.add_argument("--agent", default="", metavar="NAME", help="agent making the call")
    command.set_defaults(run=_run_policy)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        code: int = args.run(args)
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        # The reader left, as in `| head`. Keep the interpreter's own flush quiet and
        # exit as a shell reports SIGPIPE, so an unread denial never looks like success.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"signal-gating: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
