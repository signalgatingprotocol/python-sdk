"""YAML policy loading and compilation to a PolicyEngine."""

from __future__ import annotations

import fnmatch
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from signal_gating.security.enforcement import Decision, PolicyEngine
from signal_gating.security.risk import RiskLevel, ToolRisk


@dataclass(slots=True, frozen=True)
class PolicyRule:
    """One ordered rule: the first matching rule wins."""

    tool_patterns: tuple[str, ...] = ()
    agent_patterns: tuple[str, ...] = ()
    risk_levels: tuple[RiskLevel, ...] = ()
    action: str = "deny"  # allow | deny | require_approval
    approver_name: str = ""


@dataclass(slots=True)
class Policy:
    """A compiled, versioned policy."""

    name: str
    version: int
    default: str  # allow | deny
    max_auto_approve: RiskLevel
    rules: list[PolicyRule] = field(default_factory=list)

    def matches(self, rule: PolicyRule, tool_name: str, agent_name: str,
                risk: RiskLevel | None) -> bool:
        """Whether a call meets every condition the rule sets. A rule that sets none matches all."""
        if rule.tool_patterns and not any(
            fnmatch.fnmatch(tool_name, p) for p in rule.tool_patterns
        ):
            return False
        if rule.agent_patterns and not any(
            fnmatch.fnmatch(agent_name, p) for p in rule.agent_patterns
        ):
            return False
        if rule.risk_levels and (risk is None or risk not in rule.risk_levels):
            return False
        return True

    def decide(
        self, tool_name: str, agent_name: str = "",
        risk: RiskLevel | None = None,
    ) -> Decision:
        """First matching rule wins; otherwise the default applies."""
        number = self._deciding_rule(tool_name, agent_name, risk)
        return Decision(self.default if number is None else self.rules[number - 1].action)

    def _deciding_rule(
        self, tool_name: str, agent_name: str, risk: RiskLevel | None
    ) -> int | None:
        """Number of the first matching rule, counting from 1, or None for the default."""
        for number, rule in enumerate(self.rules, 1):
            if self.matches(rule, tool_name, agent_name, risk):
                return number
        return None


def _risk_level(name: Any) -> RiskLevel:
    try:
        return RiskLevel[str(name).upper()]
    except KeyError:
        known = ", ".join(level.name for level in RiskLevel)
        raise ValueError(f"unknown risk level {name!r}; use one of {known}") from None


def _reject_unknown_keys(where: str, data: Any, known: set[str]) -> None:
    """A misspelled key must not quietly widen what a rule matches."""
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(_plain(str(key)) for key in data.keys() - known)
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")


def _plain(text: str) -> str:
    """Text from a file, safe to show in a terminal."""
    shown = text if text.isprintable() else ascii(text)[1:-1]
    return shown if len(shown) <= 40 else shown[:37] + "..."


def _names(where: str, match: dict[str, Any], key: str) -> tuple[str, ...]:
    """The names a rule matches. Only leaving the key out matches everything."""
    if key not in match:
        return ()
    names = match[key] if isinstance(match[key], list) else [match[key]]
    if not names:
        raise ValueError(f"{where} {key} is empty; leave it out to match everything")
    for name in names:
        # YAML reads a bare on, off, yes or no as a boolean, and nothing at all as None.
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where} {key} must be names, got {name!r}; quote them")
    return tuple(names)


def _action(where: str, rule: dict[str, Any]) -> str:
    """The one action a rule takes. ``allow: false`` on its own is a deny."""
    given = [action for action in ("allow", "deny", "require_approval") if action in rule]
    for action in given:
        if not isinstance(rule[action], bool):
            raise ValueError(f"{where} {action} must be true or false, got {rule[action]!r}")
    if not given:
        raise ValueError(f"{where} needs one of allow, deny or require_approval")
    chosen = [action for action in given if rule[action]]
    if len(chosen) > 1:
        raise ValueError(f"{where} sets both {' and '.join(chosen)}")
    return chosen[0] if chosen else "deny"


def load_policy_from_dict(data: dict[str, Any]) -> Policy:
    """Compile a policy mapping. Raises ``ValueError`` if any part is not understood."""
    _reject_unknown_keys(
        "policy", data, {"version", "name", "default", "max_auto_approve", "rules"}
    )
    version = data.get("version", 1)
    if isinstance(version, str) and version.isdecimal():
        version = int(version)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError(f"policy version must be a whole number, got {version!r}")
    name = str(data.get("name", "unnamed"))
    default = str(data.get("default", "deny")).lower()
    if default not in ("allow", "deny"):
        raise ValueError(f"policy default must be allow or deny, got {default!r}")
    if default == "allow":
        warnings.warn(
            "Policy default is 'allow': every unmatched tool call is permitted. "
            "This is fail-open. Prefer default: deny.",
            UserWarning,
            stacklevel=3,
        )
    max_auto = _risk_level(data.get("max_auto_approve", "READ"))

    rules: list[PolicyRule] = []
    raw_rules = data.get("rules") or []
    if not isinstance(raw_rules, list):
        raise ValueError("policy rules must be a list")
    for number, raw_rule in enumerate(raw_rules, 1):
        where = f"rule {number}"
        _reject_unknown_keys(
            where, raw_rule, {"match", "allow", "deny", "require_approval", "approver"}
        )
        match = raw_rule.get("match", {})
        _reject_unknown_keys(f"{where} match", match, {"tools", "agents", "risk"})
        action = _action(where, raw_rule)
        approver = raw_rule.get("approver", "") if action == "require_approval" else ""
        rules.append(
            PolicyRule(
                tool_patterns=_names(where, match, "tools"),
                agent_patterns=_names(where, match, "agents"),
                risk_levels=tuple(map(_risk_level, _names(where, match, "risk"))),
                action=action,
                approver_name=str(approver),
            )
        )
    return Policy(
        name=name, version=version, default=default,
        max_auto_approve=max_auto, rules=rules,
    )


def load_policy(path: str | Path) -> Policy:
    """Load a policy from a YAML file.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If any part of it is not understood. The message starts
            with the path and names the rule.
    """
    try:
        with Path(path).open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError("must contain a YAML mapping")
        return load_policy_from_dict(data)
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark
        at = f"line {mark.line + 1}, column {mark.column + 1}: " if mark else ""
        raise ValueError(f"{path}: {at}{error.problem}") from error
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error


def engine_from_policy(
    policy: Policy,
    tool_risks: dict[str, ToolRisk] | None = None,
    audit_path: str | Path | None = None,
    dry_run: bool = False,
) -> PolicyEngine:
    """Build a PolicyEngine wired to a declarative policy.

    The first matching policy rule wins. Allow still respects the engine's
    registry and risk ceiling; deny blocks without consulting an approver.
    Require-approval rules invoke ``engine.approver`` even below the ceiling.
    Unregistered tools are denied, and absent approvers or dry runs leave
    approval-required calls pending. YAML approver names are informational;
    the application configures the engine's single approval callback.
    """
    engine = PolicyEngine(
        max_auto_approve=policy.max_auto_approve,
        audit_path=audit_path,
        dry_run=dry_run,
    )
    for tool_name, risk in (tool_risks or {}).items():
        engine.register(tool_name, risk)

    base_evaluate = engine.evaluate

    def evaluate_with_policy(
        tool_name: str,
        arguments: dict[str, object] | None = None,
        agent_name: str = "",
    ) -> Decision:
        risk = engine._registry.get(tool_name)
        level = risk.level if risk else None
        verdict = policy.decide(tool_name, agent_name, level)
        number = policy._deciding_rule(tool_name, agent_name, level)
        by = f"policy {policy.name!r} v{policy.version}"
        if verdict is Decision.ALLOW:
            return base_evaluate(tool_name, arguments, agent_name)
        if verdict is Decision.REQUIRE_APPROVAL:
            if risk is None:
                return base_evaluate(tool_name, arguments, agent_name)
            return engine._require_approval(
                tool_name, arguments, agent_name, risk,
                f"{by} requires approval (rule {number})",
            )
        return engine._record(
            tool_name, agent_name, level or RiskLevel.UNKNOWN,
            Decision.DENY,
            f"{by} denies it ({'no rule matched' if number is None else f'rule {number}'})",
        )

    engine.evaluate = evaluate_with_policy  # type: ignore[method-assign]
    return engine
