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
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Any, NamedTuple

from pydantic import TypeAdapter, ValidationError

from signal_gating import demo
from signal_gating.core import Gate, Signal
from signal_gating.policy.loader import _plain, engine_from_policy, load_policy
from signal_gating.security import Decision, RiskLevel, ToolRisk

_TIME = TypeAdapter(datetime)
_WHOLE = "not one event per line"


class _Fields(Signal):
    """The part of an event that decides whether it is a repeat."""

    fields: dict[str, Any]


class _Check(NamedTuple):
    gate: Gate
    view: Callable[[dict[str, Any]], Signal]


class _UnreadableError(ValueError):
    """An input line the chosen gates cannot judge."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason + detail)
        self.reason = reason


def _shown(value: Any) -> str:
    text = ascii(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _field(event: dict[str, Any], name: str) -> Any:
    """Read a field by its exact name, or follow a dotted path into nested objects."""
    if name in event:
        return event[name]
    value: Any = event
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            found = (
                ", ".join(_plain(key) for key in list(value)[:8])
                if isinstance(value, dict)
                else _shown(value)
            )
            raise _UnreadableError(f"no field {name!r}", f"; found {found or 'nothing'}")
        value = value[part]
    return value


def _checks(args: argparse.Namespace) -> list[_Check]:
    """Build the chosen gates, in the order they run."""
    checks = []
    if args.min_priority is not None:

        def priority(event: dict[str, Any]) -> Signal:
            value = _field(event, args.priority_field)
            try:
                if isinstance(value, bool):
                    raise ValueError
                return Signal(priority=value)
            except ValueError:
                raise _UnreadableError(
                    f"{args.priority_field!r} is not a whole number", f": {_shown(value)}"
                ) from None

        checks.append(_Check(Gate.by_priority(args.min_priority), priority))
    if args.dedup is not None:

        def identity(event: dict[str, Any]) -> Signal:
            if args.key:
                fields = {name: _field(event, name) for name in args.key}
            else:
                # The SDK ignores the same three fields when it compares signals.
                ignored = {"id", "timestamp", "trace_id", args.time_field}
                fields = {k: event[k] for k in sorted(event.keys() - ignored)}
            if args.time_field is None:
                return _Fields(fields=fields)
            return _Fields(fields=fields, timestamp=_time(event, args.time_field))

        gate = Gate.deduplicate(args.dedup)
        if args.time_field is not None:
            gate = Gate._deduplicate(args.dedup, gate.name, lambda signal: signal.timestamp)
        checks.append(_Check(gate, identity))
    return checks


def _time(event: dict[str, Any], name: str) -> float:
    """Read ISO 8601 text, or Unix seconds or milliseconds. No zone means UTC."""
    value = _field(event, name)
    try:
        moment = _TIME.validate_python(value)
    except ValidationError:
        raise _UnreadableError(f"{name!r} is not a time", f": {_shown(value)}") from None
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


def _parse(line: bytes) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        split = {b"[": "jq -c '.[]'", b"{": "jq -c ."}.get(line.strip())
        if split:
            raise _UnreadableError(_WHOLE, f"; split it with: {split}") from None
        raise _UnreadableError("not valid JSON") from None
    if isinstance(event, list) and event and isinstance(event[0], dict):
        raise _UnreadableError(_WHOLE, "; split it with: jq -c '.[]'")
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
    reported: set[str] = set()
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
                if error.reason not in reported:  # Say it once, not once per line.
                    reported.add(error.reason)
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
            more = " (--explain lists each one)" if unreadable > len(reported) else ""
            parts.append(f"{unreadable} unreadable{'' if explain else more}")
        print(", ".join(parts), file=sys.stderr)
    return 1 if unreadable else 0


def _run_filter(args: argparse.Namespace) -> int:
    for option, value in (("--key", args.key), ("--time-field", args.time_field)):
        if value and args.dedup is None:
            raise ValueError(f"{option} needs --dedup")
    checks = _checks(args)
    if not checks:
        raise ValueError("choose a gate: --min-priority, --dedup or both")
    if args.events == "-":
        if sys.stdin.isatty():
            print("reading events from the terminal, one per line; Ctrl-D ends", file=sys.stderr)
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
            f"ok  {_plain(policy.name)} v{policy.version}, {len(policy.rules)} rules, "
            f"default {policy.default}, auto-approve up to {policy.max_auto_approve.name}"
        )
        return 0
    risks = {}
    if args.risk is not None:
        risks[args.tool] = ToolRisk(RiskLevel[args.risk.upper()], ("command line",), 1.0)
    engine = engine_from_policy(policy, tool_risks=risks)
    decision = engine.evaluate(args.tool, agent_name=args.agent)
    if args.risk is None:
        print(f"{args.tool} is not registered here; pass --risk to register it", file=sys.stderr)
    print(f"{decision.value}  {args.tool}  {engine.records[-1].reason}")
    return 0 if decision is Decision.ALLOW else 1


def _seconds(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds") from None


def _names(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",")]
    if not all(names):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of fields, as in service,alert")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signal-gating",
        description="Decide which events reach which agent.",
        epilog="signal-gating COMMAND --help shows the options and an example.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=version("signal-gating"))
    commands = parser.add_subparsers(title="commands", metavar="COMMAND")

    command = commands.add_parser(
        "demo",
        help="run twelve alerts through two gates",
        description="Run twelve alerts through a priority gate and a dedup gate, and check that "
        "the three real incidents get through once each. Exits 1 if they do not.",
        allow_abbrev=False,
    )
    command.set_defaults(run=lambda _: demo.main())

    command = commands.add_parser(
        "filter",
        help="run your own events through gates",
        description="Read one JSON object per line and print the lines the gates admit, unchanged. "
        "The counts go to stderr. Exits 1 if a line could not be read.",
        epilog="A field can be a path into nested objects, such as labels.severity. "
        "Example: signal-gating filter --min-priority 7 --dedup 60 --key service,fingerprint "
        "alerts.jsonl",
        allow_abbrev=False,
    )
    command.add_argument(
        "events", nargs="?", default="-", metavar="FILE", help="file to read (default: stdin)"
    )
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
        type=_seconds,
        metavar="SECONDS",
        help="drop repeats read within SECONDS of the first",
    )
    command.add_argument(
        "--key",
        type=_names,
        metavar="FIELD,...",
        help="fields that make two events the same (default: all but id, timestamp, trace_id)",
    )
    command.add_argument(
        "--time-field",
        metavar="NAME",
        help="field that holds the event's time; use it for a saved log, so --dedup "
        "goes by when events happened and not by when they are read",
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
        epilog="Example: signal-gating policy policy.yaml delete_account --risk destructive",
        allow_abbrev=False,
    )
    command.add_argument("policy", metavar="FILE", help="YAML policy file")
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
    parser = _parser()
    args = parser.parse_args(argv)
    if "run" not in args:
        parser.print_help(sys.stderr)
        return 2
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
    except OSError as error:
        where = f"{error.filename}: " if error.filename else ""
        print(f"signal-gating: {where}{error.strerror}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"signal-gating: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
