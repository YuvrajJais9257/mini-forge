"""
tests/test_sop_index.py – Tests for src/sop_index.py and src/gateway.py

Coverage
--------
SOP index
  1.  All approved SOPs are loaded; draft SOP-110 is excluded.
  2.  Returned dicts include sop_id, title, category, action, carc, rules.
  3.  Empty query returns all approved SOPs.
  4.  Keyword search by CARC code.
  5.  Keyword search by action word.
  6.  Keyword search by SOP ID.
  7.  No-match query returns empty list.
  8.  Custom sops_dir with a mix of approved and draft files.
  9.  SOP with no front matter is skipped (no status = not approved).
  10. Invalid YAML front matter is skipped gracefully.

Gateway
  11. Mock backend is selected when force_mock=True.
  12. Mock backend is selected when no GROQ_API_KEY is set.
  13. chat() returns a non-empty string in mock mode.
  14. Audit log entry is created with required fields.
  15. Audit log prompt_payload contains the system and user text.
  16. Cumulative token / cost counters accumulate across calls.
  17. BudgetExceededError raised when token limit is exceeded.
  18. BudgetExceededError raised when cost limit is exceeded.
  19. Correlation ID is threaded through every audit log entry.
  20. Audit log is append-only; multiple calls produce multiple lines.
"""

import sys
import os
import json
import textwrap
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from sop_index import SOPIndex, search_sop
from gateway import LLMGateway, BudgetExceededError, _AUDIT_LOG


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REAL_SOPS_DIR = Path(__file__).parent.parent / "sops"


def _make_sop(tmp_path: Path, filename: str, content: str) -> Path:
    p = tmp_path / filename
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 1. Draft SOP excluded; approved SOPs loaded
# ---------------------------------------------------------------------------

class TestApprovedSOPsOnly:
    def setup_method(self):
        self.index = SOPIndex(sops_dir=REAL_SOPS_DIR)

    def test_draft_sop_110_excluded(self):
        ids = self.index.all_sop_ids
        assert "SOP-110" not in ids, f"Draft SOP-110 leaked into index: {ids}"

    def test_approved_sops_present(self):
        ids = self.index.all_sop_ids
        for expected in ["SOP-101", "SOP-102", "SOP-103", "SOP-104",
                         "SOP-105", "SOP-106", "SOP-199"]:
            assert expected in ids, f"{expected} missing from index"

    def test_total_approved_count(self):
        # 7 approved out of 8 files (SOP-110 is draft)
        assert len(self.index.all_sop_ids) == 7


# ---------------------------------------------------------------------------
# 2. Result dict shape
# ---------------------------------------------------------------------------

class TestResultShape:
    def test_required_keys_present(self):
        index = SOPIndex(sops_dir=REAL_SOPS_DIR)
        results = index.search("CARC 197")
        assert len(results) >= 1
        required = {"sop_id", "title", "category", "action", "carc", "rules"}
        for r in results:
            assert required.issubset(r.keys()), f"Missing keys in {r}"

    def test_body_not_exposed(self):
        # 'body' should not be in the search results (kept internal)
        index = SOPIndex(sops_dir=REAL_SOPS_DIR)
        results = index.search("")
        for r in results:
            assert "body" not in r


# ---------------------------------------------------------------------------
# 3–7. Search behaviour
# ---------------------------------------------------------------------------

class TestSearch:
    def setup_method(self):
        self.index = SOPIndex(sops_dir=REAL_SOPS_DIR)

    def test_empty_query_returns_all(self):
        results = self.index.search("")
        assert len(results) == 7

    def test_carc_197_matches_sop102(self):
        results = self.index.search("197")
        ids = [r["sop_id"] for r in results]
        assert "SOP-102" in ids

    def test_carc_29_matches_sop103(self):
        results = self.index.search("29")
        ids = [r["sop_id"] for r in results]
        assert "SOP-103" in ids

    def test_action_keyword_match(self):
        results = self.index.search("correct_and_resubmit")
        ids = [r["sop_id"] for r in results]
        assert "SOP-101" in ids

    def test_sop_id_search(self):
        results = self.index.search("SOP-104")
        assert len(results) >= 1
        assert results[0]["sop_id"] == "SOP-104"

    def test_no_match_returns_empty(self):
        results = self.index.search("zzz_nonexistent_term_xyzzy")
        assert results == []

    def test_case_insensitive_search(self):
        results_lower = self.index.search("authorization")
        results_upper = self.index.search("AUTHORIZATION")
        assert len(results_lower) == len(results_upper)


# ---------------------------------------------------------------------------
# 8. Custom sops_dir with mixed statuses
# ---------------------------------------------------------------------------

class TestCustomDir:
    def test_mixed_dir(self, tmp_path):
        _make_sop(tmp_path, "SOP-A.md", textwrap.dedent("""\
            ---
            status: approved
            ---
            # SOP-A: Alpha Test
            Action: do_alpha
            1. Step one of alpha.
        """))
        _make_sop(tmp_path, "SOP-B.md", textwrap.dedent("""\
            ---
            status: draft
            ---
            # SOP-B: Beta Draft
            Action: do_beta
            1. This should not appear.
        """))
        index = SOPIndex(sops_dir=tmp_path)
        assert index.all_sop_ids == ["SOP-A"]
        results = index.search("beta")
        assert results == []

    def test_rules_parsed(self, tmp_path):
        _make_sop(tmp_path, "SOP-C.md", textwrap.dedent("""\
            ---
            status: approved
            ---
            # SOP-C: Rules Test
            Action: test_action
            1. First rule text.
            2. Second rule text.
            3. Third rule text.
        """))
        index = SOPIndex(sops_dir=tmp_path)
        result = index.search("SOP-C")[0]
        assert len(result["rules"]) == 3
        assert result["rules"][0] == "First rule text."

    def test_carc_extracted(self, tmp_path):
        _make_sop(tmp_path, "SOP-D.md", textwrap.dedent("""\
            ---
            status: approved
            ---
            # SOP-D: CARC Test (CARC 999)
            Action: test_carc
            Applies when CARC 999 is received.
            1. Handle it.
        """))
        index = SOPIndex(sops_dir=tmp_path)
        result = index.search("SOP-D")[0]
        assert "999" in result["carc"]


# ---------------------------------------------------------------------------
# 9. Missing front matter → skipped
# ---------------------------------------------------------------------------

class TestNoFrontMatter:
    def test_no_front_matter_skipped(self, tmp_path):
        _make_sop(tmp_path, "SOP-X.md", textwrap.dedent("""\
            # SOP-X: No front matter
            Action: do_x
            1. This SOP has no YAML front matter at all.
        """))
        index = SOPIndex(sops_dir=tmp_path)
        assert index.all_sop_ids == []


# ---------------------------------------------------------------------------
# 10. Invalid YAML front matter → skipped gracefully
# ---------------------------------------------------------------------------

class TestInvalidYAML:
    def test_invalid_yaml_skipped(self, tmp_path):
        _make_sop(tmp_path, "SOP-Y.md", textwrap.dedent("""\
            ---
            status: approved
            bad_yaml: [unclosed
            ---
            # SOP-Y: Bad YAML
        """))
        # Should not raise; file is simply skipped
        index = SOPIndex(sops_dir=tmp_path)
        assert index.all_sop_ids == []


# ---------------------------------------------------------------------------
# Module-level search_sop() function
# ---------------------------------------------------------------------------

class TestModuleLevelFunction:
    def test_returns_list(self):
        results = search_sop("CARC 16")
        assert isinstance(results, list)

    def test_sop110_never_returned(self):
        # Brute-force: search for content that only exists in SOP-110
        results = search_sop("write-off")
        ids = [r["sop_id"] for r in results]
        assert "SOP-110" not in ids


# ===========================================================================
# Gateway tests
# ===========================================================================

class TestGatewayMockBackend:
    def test_mock_selected_when_forced(self, tmp_path):
        gw = LLMGateway(force_mock=True)
        assert gw.is_mock is True

    def test_mock_selected_when_no_key(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        gw = LLMGateway()
        assert gw.is_mock is True

    def test_chat_returns_string(self, tmp_path):
        gw = LLMGateway(force_mock=True)
        result = gw.chat("system prompt", "user message")
        assert isinstance(result, str)
        assert len(result) > 0


class TestAuditLog:
    def test_audit_log_created(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(correlation_id="test-audit-001", force_mock=True)
        gw.chat("sys", "usr")
        assert log_path.exists()

    def test_audit_log_has_required_fields(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(correlation_id="test-audit-002", force_mock=True)
        gw.chat("system prompt text", "user message text")

        lines = log_path.read_text().strip().splitlines()
        record = json.loads(lines[0])

        required = {
            "ts", "correlation_id", "model", "prompt_tokens",
            "completion_tokens", "total_tokens", "cost_usd",
            "cumulative_tokens", "cumulative_cost", "mock",
            "prompt_payload", "response_text",
        }
        assert required.issubset(record.keys())

    def test_prompt_payload_contains_system_and_user(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(correlation_id="test-payload", force_mock=True)
        gw.chat("MY_SYSTEM_PROMPT", "MY_USER_MESSAGE")

        record = json.loads(log_path.read_text().strip())
        payload = record["prompt_payload"]
        assert "MY_SYSTEM_PROMPT" in payload
        assert "MY_USER_MESSAGE" in payload

    def test_correlation_id_in_audit_record(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(correlation_id="UNIQUE-CID-XYZ", force_mock=True)
        gw.chat("s", "u")

        record = json.loads(log_path.read_text().strip())
        assert record["correlation_id"] == "UNIQUE-CID-XYZ"

    def test_multiple_calls_append_multiple_lines(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(correlation_id="multi-call", force_mock=True)
        gw.chat("s", "u1")
        gw.chat("s", "u2")
        gw.chat("s", "u3")

        lines = log_path.read_text().strip().splitlines()
        assert len(lines) == 3
        # Every line must be valid JSON
        for line in lines:
            json.loads(line)


class TestBudgetEnforcement:
    def test_token_limit_raises(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        # Patch agents.yaml limits to something tiny
        monkeypatch.setattr(
            "gateway._load_agent_limits",
            lambda *_: {"max_tokens_per_run": 1, "max_cost_usd_per_run": 999.0},
        )
        gw = LLMGateway(force_mock=True)
        # First call: cumulative tokens will exceed limit=1 on the pre-check
        with pytest.raises(BudgetExceededError, match="Token budget exceeded"):
            gw.chat("system", "user message long enough to exceed one token")

    def test_cost_limit_raises(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        monkeypatch.setattr(
            "gateway._load_agent_limits",
            lambda *_: {"max_tokens_per_run": 999_999, "max_cost_usd_per_run": 0.0},
        )
        gw = LLMGateway(force_mock=True)
        with pytest.raises(BudgetExceededError, match="Cost budget exceeded"):
            gw.chat("system", "user")

    def test_cumulative_tokens_accumulate(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(force_mock=True)
        gw.chat("s", "u")
        after_one = gw.cumulative_tokens
        gw.chat("s", "u")
        after_two = gw.cumulative_tokens
        assert after_two > after_one

    def test_cumulative_cost_accumulates(self, tmp_path, monkeypatch):
        log_path = tmp_path / "model_calls.jsonl"
        monkeypatch.setattr("gateway._AUDIT_LOG", log_path)
        monkeypatch.setattr("gateway._LOGS_DIR", tmp_path)

        gw = LLMGateway(force_mock=True)
        gw.chat("s", "u")
        after_one = gw.cumulative_cost
        gw.chat("s", "u")
        assert gw.cumulative_cost > after_one
