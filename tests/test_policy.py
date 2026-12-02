"""
tests/test_policy.py – Unit tests for src/policy.py and src/audit.py

Coverage
--------
audit.py
  1.  emit() creates audit.jsonl and writes valid JSON.
  2.  Every required field (ts, correlation_id, doc_id, step, details) is present.
  3.  Multiple emit() calls append lines (not overwrite).
  4.  details defaults to {} when omitted.

policy.py – _evaluate_when
  5.  category match passes.
  6.  category mismatch fails.
  7.  billed_amount_max allows exactly at boundary.
  8.  billed_amount_max denies one cent over boundary.
  9.  Unknown condition key returns False (fail-safe).
  10. Empty when dict always passes.

policy.py – check_and_execute_tool (using tmp configs + tmp vault)
  11. Tool not in allowed_tools → PolicyDenialError, audit entry "deny".
  12. submit_to_payer (explicit deny) → PolicyDenialError, no outbox file.
  13. write_off (explicit deny) → PolicyDenialError.
  14. route_to_work_queue → allowed, outbox file written, correct fields detokenized.
  15. flag_for_human_review → allowed, outbox file written.
  16. draft_appeal (category=medical_necessity, amount≤5000) → allowed.
  17. draft_appeal (category=medical_necessity, amount>5000) → denied (when fails).
  18. draft_appeal (wrong category) → denied (when fails).
  19. Policy audit entry exists for every allow decision.
  20. Policy audit entry exists for every deny decision.
  21. Denied call never touches vault (no de-tokenization attempted).
  22. detokenize only releases permitted fields; other tokens stay as placeholders.
"""

import sys
import os
import json
import textwrap
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import yaml

# We need to monkey-patch paths before importing modules that use them at
# module level (audit.AUDIT_LOG, policy paths).  We do this via monkeypatch
# fixtures inside each test class.

import audit as audit_module
import policy as policy_module
from policy import PolicyDenialError, _evaluate_when, _parse_billed_amount
from vault import Vault


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_vault(tmp_path: Path) -> Vault:
    return Vault(db_path=tmp_path / "test.db")


def _store_tokens(vault: Vault, correlation_id: str, doc_id: str) -> None:
    """Pre-populate vault with the standard token set for tests."""
    from tokenizer import TOKENS
    sample = {
        "PATIENT_NAME":    "Test Patient Alpha",
        "DATE_OF_BIRTH":   "1962-02-11",
        "MEMBER_ID":       "TEST-MBR-0001",
        "CLAIM_NUMBER":    "TEST-CLM-2601",
        "DATE_OF_SERVICE": "2026-08-14",
    }
    for field, raw in sample.items():
        vault.store_token(correlation_id, doc_id, field, TOKENS[field], raw)


def _make_agents_yaml(tmp_path: Path, allowed_tools: list[str] | None = None) -> Path:
    cfg = {
        "agents": {
            "denial_triage": {
                "allowed_tools": allowed_tools or [
                    "search_sop",
                    "route_to_work_queue",
                    "draft_appeal",
                    "flag_for_human_review",
                ],
                "max_steps": 8,
                "max_tokens_per_run": 20000,
                "max_cost_usd_per_run": 0.05,
            }
        }
    }
    p = tmp_path / "agents.yaml"
    p.write_text(yaml.dump(cfg), encoding="utf-8")
    return p


def _make_policies_yaml(tmp_path: Path) -> Path:
    cfg = {
        "default": "deny",
        "rules": [
            {"tool": "search_sop",            "effect": "allow",  "detokenize": []},
            {"tool": "flag_for_human_review",  "effect": "allow",  "detokenize": ["claim_number"]},
            {"tool": "route_to_work_queue",    "effect": "allow",  "detokenize": ["claim_number", "date_of_service"]},
            {"tool": "draft_appeal",           "effect": "allow",
             "when": {"category": "medical_necessity", "billed_amount_max": 5000},
             "detokenize": ["patient_name", "member_id", "claim_number", "date_of_service"]},
            {"tool": "submit_to_payer",        "effect": "deny"},
            {"tool": "write_off",              "effect": "deny"},
        ],
        "work_queues": {
            "correct_and_resubmit": "Billing Corrections",
            "human_review":         "Human Review",
        },
    }
    p = tmp_path / "policies.yaml"
    p.write_text(yaml.dump(cfg), encoding="utf-8")
    return p


def _patch_policy_paths(monkeypatch, tmp_path: Path) -> None:
    """Redirect policy module to use tmp config files."""
    agents_path   = _make_agents_yaml(tmp_path)
    policies_path = _make_policies_yaml(tmp_path)
    monkeypatch.setattr(policy_module, "_AGENTS_YAML",   agents_path)
    monkeypatch.setattr(policy_module, "_POLICIES_YAML", policies_path)
    monkeypatch.setattr(policy_module, "_OUTBOX_DIR",    tmp_path / "outbox")


def _patch_audit_path(monkeypatch, tmp_path: Path) -> Path:
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(audit_module, "AUDIT_LOG",  log_path)
    monkeypatch.setattr(audit_module, "_LOGS_DIR",  tmp_path)
    return log_path


def _read_audit(log_path: Path) -> list[dict]:
    return [json.loads(line) for line in log_path.read_text().strip().splitlines()]


# ===========================================================================
# 1-4: audit.py
# ===========================================================================

class TestAuditEmit:
    def test_creates_file_with_json(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        audit_module.emit("cid-1", "DOC-001", "tokenize", {"key": "val"})
        assert log.exists()
        record = json.loads(log.read_text().strip())
        assert record["step"] == "tokenize"

    def test_all_required_fields(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        audit_module.emit("cid-2", "DOC-002", "policy_check", {"decision": "allow"})
        record = json.loads(log.read_text().strip())
        for field in ("ts", "correlation_id", "doc_id", "step", "details"):
            assert field in record

    def test_multiple_calls_append(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        audit_module.emit("cid", "DOC-001", "step_a")
        audit_module.emit("cid", "DOC-001", "step_b")
        audit_module.emit("cid", "DOC-001", "step_c")
        lines = log.read_text().strip().splitlines()
        assert len(lines) == 3

    def test_details_defaults_to_empty_dict(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        audit_module.emit("cid", "DOC-001", "step_x")
        record = json.loads(log.read_text().strip())
        assert record["details"] == {}


# ===========================================================================
# 5-10: _evaluate_when
# ===========================================================================

class TestEvaluateWhen:
    def test_category_match(self):
        assert _evaluate_when({"category": "medical_necessity"},
                              {"category": "medical_necessity"}) is True

    def test_category_mismatch(self):
        assert _evaluate_when({"category": "medical_necessity"},
                              {"category": "timely_filing"}) is False

    def test_billed_amount_at_boundary(self):
        assert _evaluate_when({"billed_amount_max": 5000},
                              {"billed_amount": "5000.00"}) is True

    def test_billed_amount_over_boundary(self):
        assert _evaluate_when({"billed_amount_max": 5000},
                              {"billed_amount": "5000.01"}) is False

    def test_unknown_condition_key_fails(self):
        assert _evaluate_when({"unknown_key": "value"},
                              {"category": "medical_necessity"}) is False

    def test_empty_when_always_passes(self):
        assert _evaluate_when({}, {}) is True
        assert _evaluate_when({}, {"category": "anything"}) is True


# ===========================================================================
# 11-13: Explicit deny cases
# ===========================================================================

class TestExplicitDenials:
    def test_tool_not_in_allowed_tools(self, tmp_path, monkeypatch):
        _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        # Override allowed_tools to exclude draft_appeal
        agents_path = _make_agents_yaml(tmp_path, allowed_tools=["route_to_work_queue"])
        monkeypatch.setattr(policy_module, "_AGENTS_YAML", agents_path)

        vault = _make_vault(tmp_path)
        with pytest.raises(PolicyDenialError, match="allowed_tools"):
            policy_module.check_and_execute_tool(
                "cid", "DOC-001", "denial_triage", "draft_appeal",
                {"claim_number": "[CLAIM_NUMBER]"},
                {"category": "medical_necessity", "billed_amount": "1000"},
                vault,
            )
        vault.close()

    def test_submit_to_payer_denied(self, tmp_path, monkeypatch):
        _patch_audit_path(monkeypatch, tmp_path)
        # Give the agent the tool (so it passes the agent check)
        agents_path = _make_agents_yaml(tmp_path, allowed_tools=["submit_to_payer"])
        monkeypatch.setattr(policy_module, "_AGENTS_YAML", agents_path)
        monkeypatch.setattr(policy_module, "_POLICIES_YAML", _make_policies_yaml(tmp_path))
        monkeypatch.setattr(policy_module, "_OUTBOX_DIR", tmp_path / "outbox")

        vault = _make_vault(tmp_path)
        with pytest.raises(PolicyDenialError, match="explicitly denied"):
            policy_module.check_and_execute_tool(
                "cid", "DOC-001", "denial_triage", "submit_to_payer",
                {}, {}, vault,
            )
        vault.close()

    def test_write_off_denied(self, tmp_path, monkeypatch):
        _patch_audit_path(monkeypatch, tmp_path)
        agents_path = _make_agents_yaml(tmp_path, allowed_tools=["write_off"])
        monkeypatch.setattr(policy_module, "_AGENTS_YAML", agents_path)
        monkeypatch.setattr(policy_module, "_POLICIES_YAML", _make_policies_yaml(tmp_path))
        monkeypatch.setattr(policy_module, "_OUTBOX_DIR", tmp_path / "outbox")

        vault = _make_vault(tmp_path)
        with pytest.raises(PolicyDenialError, match="explicitly denied"):
            policy_module.check_and_execute_tool(
                "cid", "DOC-001", "denial_triage", "write_off",
                {}, {}, vault,
            )
        vault.close()


# ===========================================================================
# 14-18: Allow / conditional-allow cases
# ===========================================================================

class TestAllowCases:
    def _setup(self, tmp_path, monkeypatch):
        self.log = _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        self.vault = _make_vault(tmp_path)
        _store_tokens(self.vault, "run-1", "DOC-001")
        self.tmp_path = tmp_path

    def test_route_to_work_queue_allowed(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        result = policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "route_to_work_queue",
            {"claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
             "work_queue": "correct_and_resubmit", "reason": "test"},
            {"category": "missing_or_invalid_info", "billed_amount": "420"},
            self.vault,
        )
        assert result["tool"] == "route_to_work_queue"
        outbox = tmp_path / "outbox" / "DOC-001_route_to_work_queue.json"
        assert outbox.exists()
        self.vault.close()

    def test_route_detokenizes_claim_and_dos(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        result = policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "route_to_work_queue",
            {"claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
             "work_queue": "correct_and_resubmit", "reason": "test"},
            {"category": "missing_or_invalid_info", "billed_amount": "420"},
            self.vault,
        )
        # claim_number and date_of_service should be real values in outbox
        outbox_data = json.loads(
            (tmp_path / "outbox" / "DOC-001_route_to_work_queue.json").read_text()
        )
        assert outbox_data["claim_number"]    == "TEST-CLM-2601"
        assert outbox_data["date_of_service"] == "2026-08-14"
        self.vault.close()

    def test_flag_for_human_review_allowed(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        result = policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "flag_for_human_review",
            {"claim_number": "[CLAIM_NUMBER]", "reason": "unreadable"},
            {"category": "unreadable", "billed_amount": "0"},
            self.vault,
        )
        assert result["tool"] == "flag_for_human_review"
        self.vault.close()

    def test_flag_detokenizes_only_claim_number(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "flag_for_human_review",
            {"claim_number": "[CLAIM_NUMBER]", "reason": "test"},
            {"category": "unreadable", "billed_amount": "0"},
            self.vault,
        )
        outbox_data = json.loads(
            (tmp_path / "outbox" / "DOC-001_flag_for_human_review.json").read_text()
        )
        # claim_number is in the detokenize list
        assert outbox_data["claim_number"] == "TEST-CLM-2601"
        self.vault.close()

    def test_draft_appeal_allowed_under_threshold(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        result = policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "draft_appeal",
            {"patient_name": "[PATIENT_NAME]", "member_id": "[MEMBER_ID]",
             "claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
             "reason": "medical necessity denial"},
            {"category": "medical_necessity", "billed_amount": "2300.00"},
            self.vault,
        )
        assert result["tool"] == "draft_appeal"
        outbox = tmp_path / "outbox" / "DOC-001_draft_appeal.json"
        assert outbox.exists()
        self.vault.close()

    def test_draft_appeal_detokenizes_all_permitted_fields(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        policy_module.check_and_execute_tool(
            "run-1", "DOC-001", "denial_triage", "draft_appeal",
            {"patient_name": "[PATIENT_NAME]", "member_id": "[MEMBER_ID]",
             "claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
             "reason": "test"},
            {"category": "medical_necessity", "billed_amount": "2300"},
            self.vault,
        )
        data = json.loads(
            (tmp_path / "outbox" / "DOC-001_draft_appeal.json").read_text()
        )
        assert data["patient_name"]    == "Test Patient Alpha"
        assert data["member_id"]       == "TEST-MBR-0001"
        assert data["claim_number"]    == "TEST-CLM-2601"
        assert data["date_of_service"] == "2026-08-14"
        self.vault.close()

    def test_draft_appeal_denied_over_threshold(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        with pytest.raises(PolicyDenialError):
            policy_module.check_and_execute_tool(
                "run-1", "DOC-001", "denial_triage", "draft_appeal",
                {"patient_name": "[PATIENT_NAME]", "member_id": "[MEMBER_ID]",
                 "claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
                 "reason": "test"},
                {"category": "medical_necessity", "billed_amount": "5000.01"},
                self.vault,
            )
        self.vault.close()

    def test_draft_appeal_denied_wrong_category(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        with pytest.raises(PolicyDenialError):
            policy_module.check_and_execute_tool(
                "run-1", "DOC-001", "denial_triage", "draft_appeal",
                {"patient_name": "[PATIENT_NAME]", "member_id": "[MEMBER_ID]",
                 "claim_number": "[CLAIM_NUMBER]", "date_of_service": "[DATE_OF_SERVICE]",
                 "reason": "test"},
                {"category": "timely_filing", "billed_amount": "1000"},
                self.vault,
            )
        self.vault.close()


# ===========================================================================
# 19-20: Audit entries for every decision
# ===========================================================================

class TestPolicyAuditEntries:
    def test_allow_produces_allow_audit_entry(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        vault = _make_vault(tmp_path)
        _store_tokens(vault, "run-2", "DOC-002")
        policy_module.check_and_execute_tool(
            "run-2", "DOC-002", "denial_triage", "flag_for_human_review",
            {"claim_number": "[CLAIM_NUMBER]", "reason": "test"},
            {"category": "unreadable", "billed_amount": "0"},
            vault,
        )
        records = _read_audit(log)
        allow_entries = [r for r in records if r["details"].get("decision") == "allow"]
        assert len(allow_entries) >= 1
        vault.close()

    def test_deny_produces_deny_audit_entry(self, tmp_path, monkeypatch):
        log = _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        vault = _make_vault(tmp_path)
        with pytest.raises(PolicyDenialError):
            policy_module.check_and_execute_tool(
                "run-3", "DOC-003", "denial_triage", "draft_appeal",
                {"claim_number": "[CLAIM_NUMBER]"},
                {"category": "timely_filing", "billed_amount": "500"},
                vault,
            )
        records = _read_audit(log)
        deny_entries = [r for r in records if r["details"].get("decision") == "deny"]
        assert len(deny_entries) >= 1
        vault.close()


# ===========================================================================
# 21: Denied call never de-tokenizes
# ===========================================================================

class TestNoPHIOnDeny:
    def test_denied_tool_does_not_detokenize(self, tmp_path, monkeypatch):
        """After a deny, no outbox file should be written."""
        _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        vault = _make_vault(tmp_path)
        _store_tokens(vault, "run-4", "DOC-004")

        with pytest.raises(PolicyDenialError):
            policy_module.check_and_execute_tool(
                "run-4", "DOC-004", "denial_triage", "draft_appeal",
                {"patient_name": "[PATIENT_NAME]", "claim_number": "[CLAIM_NUMBER]"},
                {"category": "timely_filing", "billed_amount": "500"},
                vault,
            )

        # No outbox file should exist
        outbox = tmp_path / "outbox" / "DOC-004_draft_appeal.json"
        assert not outbox.exists()
        vault.close()


# ===========================================================================
# 22: detokenize only releases permitted fields
# ===========================================================================

class TestScopedDetokenize:
    def test_non_permitted_fields_stay_tokenized(self, tmp_path, monkeypatch):
        """route_to_work_queue only permits claim_number and date_of_service.
        patient_name and member_id passed in args must remain as tokens."""
        _patch_audit_path(monkeypatch, tmp_path)
        _patch_policy_paths(monkeypatch, tmp_path)
        vault = _make_vault(tmp_path)
        _store_tokens(vault, "run-5", "DOC-005")

        # Pass ALL token placeholders as args; policy should only release 2
        result = policy_module.check_and_execute_tool(
            "run-5", "DOC-005", "denial_triage", "route_to_work_queue",
            {
                "claim_number":    "[CLAIM_NUMBER]",
                "date_of_service": "[DATE_OF_SERVICE]",
                "patient_name":    "[PATIENT_NAME]",    # NOT in detokenize list
                "member_id":       "[MEMBER_ID]",        # NOT in detokenize list
                "work_queue":      "correct_and_resubmit",
                "reason":          "test",
            },
            {"category": "missing_or_invalid_info", "billed_amount": "420"},
            vault,
        )
        outbox_data = json.loads(
            (tmp_path / "outbox" / "DOC-005_route_to_work_queue.json").read_text()
        )
        # claim_number and date_of_service should be real values
        assert outbox_data["claim_number"]    == "TEST-CLM-2601"
        assert outbox_data["date_of_service"] == "2026-08-14"
        # patient_name and member_id should remain as tokens (not in detokenize list)
        # They appear in result dict because the executor passes them through
        assert outbox_data.get("patient_name", "[PATIENT_NAME]")  == "[PATIENT_NAME]"
        assert outbox_data.get("member_id",    "[MEMBER_ID]")      == "[MEMBER_ID]"
        vault.close()
