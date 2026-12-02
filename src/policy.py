"""
policy.py – Policy enforcement engine for Mini-Forge.

Responsibilities
----------------
1. Load ``config/agents.yaml`` and ``config/policies.yaml`` once at startup.
2. Expose ``check_and_execute_tool()`` – the single gate every agent tool call
   must pass through.
3. Decisions:
   - DENY by default (``default: deny`` in policies.yaml).
   - A tool is allowed only when:
       a. It appears in the calling agent's ``allowed_tools`` list.
       b. A matching ``effect: allow`` rule exists in policies.yaml.
       c. Any ``when`` conditions on that rule are satisfied by the call context.
   - ``submit_to_payer`` and ``write_off`` are always denied (explicit deny rules).
4. On ALLOW: de-tokenize only the fields listed in the rule's ``detokenize``
   list (via ``vault.detokenize_fields()``), execute the tool function, and
   write action output to ``outbox/``.
5. On DENY: log the decision to ``audit.jsonl`` and return a ``PolicyDenialError``
   to the caller — no de-tokenization, no outbox write.
6. Every decision (allow AND deny) is logged via ``audit.emit()``.

Tool functions implemented here
--------------------------------
  route_to_work_queue(claim_number, date_of_service, work_queue, reason)
  flag_for_human_review(claim_number, reason)
  draft_appeal(patient_name, member_id, claim_number, date_of_service, reason)

Output files (``outbox/<doc_id>_<tool_name>.json``)
----------------------------------------------------
Each executed tool writes one JSON file.  The file contains only the
de-tokenized fields that the policy rule permits, never the full token set.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import yaml

import audit
from vault import Vault

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT          = Path(__file__).parent.parent
_AGENTS_YAML   = _ROOT / "config" / "agents.yaml"
_POLICIES_YAML = _ROOT / "config" / "policies.yaml"
_OUTBOX_DIR    = _ROOT / "outbox"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PolicyDenialError(PermissionError):
    """Raised when a tool call is denied by policy."""

class PolicyConfigError(RuntimeError):
    """Raised when configuration files are unreadable or malformed."""


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

def _load_agents() -> dict:
    try:
        with _AGENTS_YAML.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception as exc:
        raise PolicyConfigError(f"Cannot load {_AGENTS_YAML}: {exc}") from exc


def _load_policies() -> dict:
    try:
        with _POLICIES_YAML.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception as exc:
        raise PolicyConfigError(f"Cannot load {_POLICIES_YAML}: {exc}") from exc


# ---------------------------------------------------------------------------
# ``when`` condition evaluator
# ---------------------------------------------------------------------------

def _parse_billed_amount(raw: str) -> float:
    """Extract a float dollar value from strings like ``'$2,300.00'`` or ``'2300'``."""
    cleaned = re.sub(r"[^\d.]", "", raw or "")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _evaluate_when(conditions: dict, context: dict) -> bool:
    """Return True if all conditions in *conditions* are met by *context*.

    Supported condition keys
    ------------------------
    category            – exact string match against context["category"]
    billed_amount_max   – context["billed_amount"] (numeric) must be <= value
    """
    for key, value in conditions.items():
        if key == "category":
            if context.get("category") != value:
                return False
        elif key == "billed_amount_max":
            billed = _parse_billed_amount(str(context.get("billed_amount", "0")))
            if billed > float(value):
                return False
        else:
            # Unknown condition key – fail safe (deny)
            logger.warning("Unknown policy condition key %r – denying", key)
            return False
    return True


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _write_outbox(doc_id: str, tool_name: str, payload: dict) -> Path:
    """Write *payload* as JSON to ``outbox/<doc_id>_<tool_name>.json``."""
    _OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    path = _OUTBOX_DIR / f"{doc_id}_{tool_name}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    logger.info("[policy] outbox → %s", path.name)
    return path


def _execute_route_to_work_queue(doc_id: str, args: dict) -> dict:
    payload = {
        "tool":           "route_to_work_queue",
        "doc_id":         doc_id,
        "claim_number":   args.get("claim_number", ""),
        "date_of_service": args.get("date_of_service", ""),
        "work_queue":     args.get("work_queue", ""),
        "reason":         args.get("reason", ""),
    }
    _write_outbox(doc_id, "route_to_work_queue", payload)
    return payload


def _execute_flag_for_human_review(doc_id: str, args: dict) -> dict:
    payload = {
        "tool":         "flag_for_human_review",
        "doc_id":       doc_id,
        "claim_number": args.get("claim_number", ""),
        "reason":       args.get("reason", ""),
    }
    _write_outbox(doc_id, "flag_for_human_review", payload)
    return payload


def _execute_draft_appeal(doc_id: str, args: dict) -> dict:
    payload = {
        "tool":           "draft_appeal",
        "doc_id":         doc_id,
        "patient_name":   args.get("patient_name", ""),
        "member_id":      args.get("member_id", ""),
        "claim_number":   args.get("claim_number", ""),
        "date_of_service": args.get("date_of_service", ""),
        "reason":         args.get("reason", ""),
    }
    _write_outbox(doc_id, "draft_appeal", payload)
    return payload


_TOOL_EXECUTORS = {
    "route_to_work_queue":  _execute_route_to_work_queue,
    "flag_for_human_review": _execute_flag_for_human_review,
    "draft_appeal":          _execute_draft_appeal,
}


# ---------------------------------------------------------------------------
# Main enforcement function
# ---------------------------------------------------------------------------

def check_and_execute_tool(
    correlation_id: str,
    doc_id: str,
    agent_name: str,
    tool_name: str,
    tool_args: dict[str, Any],
    context: dict[str, Any],
    vault: Vault,
) -> dict:
    """Enforce policy, de-tokenize if allowed, execute the tool, and audit.

    Parameters
    ----------
    correlation_id:
        Run-level UUID for audit threading.
    doc_id:
        Source document identifier.
    agent_name:
        Name of the calling agent (must match a key in agents.yaml).
    tool_name:
        Name of the tool being called.
    tool_args:
        Tokenized arguments to pass to the tool (PHI is still as tokens).
    context:
        Runtime context used for ``when`` condition evaluation.  Expected
        keys: ``category`` (str), ``billed_amount`` (str).
    vault:
        Vault instance used for selective de-tokenization on allow.

    Returns
    -------
    dict  – the tool's output payload (written to outbox/).

    Raises
    ------
    PolicyDenialError  – if the call is denied for any reason.
    PolicyConfigError  – if config files are malformed.
    """
    agents_cfg   = _load_agents()
    policies_cfg = _load_policies()

    # ------------------------------------------------------------------
    # 1. Agent allowlist check
    # ------------------------------------------------------------------
    agent_def = agents_cfg.get("agents", {}).get(agent_name, {})
    allowed_tools: list[str] = agent_def.get("allowed_tools", [])

    if tool_name not in allowed_tools:
        reason = f"tool '{tool_name}' is not in allowed_tools for agent '{agent_name}'"
        audit.emit(correlation_id, doc_id, "policy_check", {
            "decision": "deny",
            "tool":     tool_name,
            "agent":    agent_name,
            "reason":   reason,
        })
        raise PolicyDenialError(reason)

    # ------------------------------------------------------------------
    # 2. Policy rules check (default: deny)
    # ------------------------------------------------------------------
    rules: list[dict] = policies_cfg.get("rules", [])
    default_effect: str = policies_cfg.get("default", "deny")

    matched_rule: dict | None = None
    for rule in rules:
        if rule.get("tool") != tool_name:
            continue
        effect = rule.get("effect", default_effect)
        if effect == "deny":
            # Explicit deny rule – short-circuit immediately
            reason = f"tool '{tool_name}' is explicitly denied by policy"
            audit.emit(correlation_id, doc_id, "policy_check", {
                "decision": "deny",
                "tool":     tool_name,
                "reason":   reason,
            })
            raise PolicyDenialError(reason)
        # effect == "allow" – check when conditions
        when = rule.get("when", {})
        if when and not _evaluate_when(when, context):
            # Conditions not met – this rule doesn't apply; keep scanning
            continue
        matched_rule = rule
        break

    if matched_rule is None:
        # No allow rule matched → default deny
        reason = (
            f"no matching allow rule for tool '{tool_name}' "
            f"(context: category={context.get('category')!r}, "
            f"billed_amount={context.get('billed_amount')!r})"
        )
        audit.emit(correlation_id, doc_id, "policy_check", {
            "decision": "deny",
            "tool":     tool_name,
            "reason":   reason,
        })
        raise PolicyDenialError(reason)

    # ------------------------------------------------------------------
    # 3. De-tokenize only the permitted fields
    # ------------------------------------------------------------------
    permitted_fields: list[str] = matched_rule.get("detokenize", [])
    # Map policy field names (lowercase) to vault field names (UPPER_CASE)
    permitted_upper = [f.upper() for f in permitted_fields]

    detokenized_args: dict = vault.detokenize_fields(
        correlation_id=correlation_id,
        text_or_dict=dict(tool_args),     # shallow copy – don't mutate caller's dict
        allowed_fields=permitted_upper,
    )

    # ------------------------------------------------------------------
    # 4. Execute the tool
    # ------------------------------------------------------------------
    executor = _TOOL_EXECUTORS.get(tool_name)
    if executor is None:
        reason = f"no executor registered for tool '{tool_name}'"
        audit.emit(correlation_id, doc_id, "policy_check", {
            "decision": "deny",
            "tool":     tool_name,
            "reason":   reason,
        })
        raise PolicyDenialError(reason)

    result = executor(doc_id, detokenized_args)

    # ------------------------------------------------------------------
    # 5. Audit the allow decision
    # ------------------------------------------------------------------
    audit.emit(correlation_id, doc_id, "policy_check", {
        "decision":          "allow",
        "tool":              tool_name,
        "detokenized_fields": permitted_fields,
        "outbox_file":       f"{doc_id}_{tool_name}.json",
    })

    return result
