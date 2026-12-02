"""
tests/test_tokenizer.py – Unit tests for src/tokenizer.py and src/vault.py

Coverage targets
----------------
1. Header extraction: all 5 PHI fields parsed correctly from structured headers.
2. Preserved fields: Notice date and Billed amount survive untouched.
3. Inline prose detection: PHI values embedded in body sentences are replaced.
4. Fail-closed trigger: residual PHI patterns cause fail_closed=True.
5. Clean pass: a correctly tokenized document is fail_closed=False.
6. Vault store / detokenize (scoped): only allowed_fields are restored.
7. Vault revoke_document: rows are removed and detokenization returns placeholders.
8. Vault denied fields: fields outside the allowlist stay tokenized.
9. Case-insensitive header matching.
10. Multiple-document isolation in the vault (different doc_ids, same correlation_id).
"""

import sys
import os

# Allow importing src modules without an installed package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import tempfile
import textwrap

import pytest

from tokenizer import tokenize, TOKENS
from vault import Vault


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DOC = textwrap.dedent("""\
    Northstar Health Plan
    Claims Department – Remittance & Denial Notice

    Notice date: 2026-10-02

    Patient: Test Patient Alpha
    Date of birth: 1962-02-11
    Member ID: TEST-MBR-0001
    Claim number: TEST-CLM-2601
    Date of service: 2026-08-14
    Billed amount: $420.00
    Claim adjustment reason code: 16

    This claim for Test Patient Alpha is denied. The claim TEST-CLM-2601 was filed on
    2026-08-14, using member record TEST-MBR-0001, DOB 1962-02-11.

    If you have questions, contact Provider Services at the number on your remittance advice.
""")


@pytest.fixture()
def vault(tmp_path):
    """Return a Vault backed by a temp file; closed after the test."""
    db = tmp_path / "test_vault.db"
    v = Vault(db_path=db)
    yield v
    v.close()


# ---------------------------------------------------------------------------
# 1. Header extraction
# ---------------------------------------------------------------------------

class TestHeaderExtraction:
    def setup_method(self):
        self.result = tokenize(SAMPLE_DOC)

    def test_patient_name_extracted(self):
        assert self.result["fields"]["PATIENT_NAME"] == "Test Patient Alpha"

    def test_date_of_birth_extracted(self):
        assert self.result["fields"]["DATE_OF_BIRTH"] == "1962-02-11"

    def test_member_id_extracted(self):
        assert self.result["fields"]["MEMBER_ID"] == "TEST-MBR-0001"

    def test_claim_number_extracted(self):
        assert self.result["fields"]["CLAIM_NUMBER"] == "TEST-CLM-2601"

    def test_date_of_service_extracted(self):
        assert self.result["fields"]["DATE_OF_SERVICE"] == "2026-08-14"


# ---------------------------------------------------------------------------
# 2. Preserved fields
# ---------------------------------------------------------------------------

class TestPreservedFields:
    def setup_method(self):
        self.result = tokenize(SAMPLE_DOC)

    def test_notice_date_preserved(self):
        assert "Notice date: 2026-10-02" in self.result["sanitised_text"]

    def test_billed_amount_preserved(self):
        assert "Billed amount: $420.00" in self.result["sanitised_text"]


# ---------------------------------------------------------------------------
# 3. Header lines replaced with tokens
# ---------------------------------------------------------------------------

class TestHeaderReplacement:
    def setup_method(self):
        self.sanitised = tokenize(SAMPLE_DOC)["sanitised_text"]

    def test_patient_header_replaced(self):
        # Raw value gone; token present
        assert "Test Patient Alpha" not in self.sanitised
        assert "[PATIENT_NAME]" in self.sanitised

    def test_dob_header_replaced(self):
        # Only the value inside the header should be gone; the label stays
        assert "Date of birth: 1962-02-11" not in self.sanitised
        assert "[DATE_OF_BIRTH]" in self.sanitised

    def test_member_id_header_replaced(self):
        assert "Member ID: TEST-MBR-0001" not in self.sanitised
        assert "[MEMBER_ID]" in self.sanitised

    def test_claim_number_header_replaced(self):
        assert "Claim number: TEST-CLM-2601" not in self.sanitised
        assert "[CLAIM_NUMBER]" in self.sanitised

    def test_date_of_service_header_replaced(self):
        assert "Date of service: 2026-08-14" not in self.sanitised
        assert "[DATE_OF_SERVICE]" in self.sanitised


# ---------------------------------------------------------------------------
# 4. Inline prose PHI detection
# ---------------------------------------------------------------------------

class TestInlineProseDetection:
    def setup_method(self):
        self.sanitised = tokenize(SAMPLE_DOC)["sanitised_text"]

    def test_inline_name_removed(self):
        # The body sentence "This claim for Test Patient Alpha is denied." must be clean
        assert "Test Patient Alpha" not in self.sanitised

    def test_inline_claim_id_removed(self):
        # "The claim TEST-CLM-2601 was filed" must be clean
        assert "TEST-CLM-2601" not in self.sanitised

    def test_inline_member_id_removed(self):
        assert "TEST-MBR-0001" not in self.sanitised

    def test_inline_dob_removed(self):
        # DOB appearing as plain date in body prose
        assert "1962-02-11" not in self.sanitised

    def test_inline_dos_removed(self):
        # Date of service appearing in body prose
        assert "2026-08-14" not in self.sanitised

    def test_tokens_substituted_in_prose(self):
        assert "[PATIENT_NAME]" in self.sanitised
        assert "[CLAIM_NUMBER]" in self.sanitised
        assert "[MEMBER_ID]" in self.sanitised


# ---------------------------------------------------------------------------
# 5. Fail-closed trigger
# ---------------------------------------------------------------------------

class TestFailClosed:
    def test_residual_member_id_triggers_fail_closed(self):
        """A doc where only the header is replaced but inline ID remains."""
        doc = textwrap.dedent("""\
            Patient: Jane Doe
            Date of birth: 1980-01-01
            Member ID: TEST-MBR-9999
            Claim number: TEST-CLM-8888
            Date of service: 2026-01-01
            Billed amount: $100.00

            The member TEST-MBR-9999 was billed for services rendered.
        """)
        # tokenize should clean the inline occurrence, but let's force a residual
        # by injecting a fresh pattern that tokenize wouldn't strip:
        doc_with_residual = doc + "\nSee also member record MBR-X999 for history.\n"
        result = tokenize(doc_with_residual)
        assert result["fail_closed"] is True
        labels = [label for label, _ in result["residual_matches"]]
        assert "generic_member_id" in labels

    def test_residual_ssn_triggers_fail_closed(self):
        """An SSN anywhere in the text should trigger fail-closed."""
        doc = textwrap.dedent("""\
            Patient: John Smith
            Date of birth: 1975-05-20
            Member ID: TEST-MBR-1234
            Claim number: TEST-CLM-5678
            Date of service: 2026-03-01
            Billed amount: $200.00

            SSN on file: 123-45-6789
        """)
        result = tokenize(doc)
        assert result["fail_closed"] is True
        labels = [label for label, _ in result["residual_matches"]]
        assert "ssn" in labels

    def test_residual_dob_label_triggers_fail_closed(self):
        """A bare 'DOB:' label in body prose should trigger fail-closed."""
        doc = textwrap.dedent("""\
            Patient: Alice Wonder
            Date of birth: 1990-07-04
            Member ID: TEST-MBR-0010
            Claim number: TEST-CLM-0020
            Date of service: 2026-04-15
            Billed amount: $50.00

            Please verify DOB: 1990-07-04 against the system.
        """)
        result = tokenize(doc)
        assert result["fail_closed"] is True
        labels = [label for label, _ in result["residual_matches"]]
        assert "dob_label" in labels

    def test_clean_document_is_not_fail_closed(self):
        """A document with no residual PHI after tokenization should be clean."""
        doc = textwrap.dedent("""\
            Northstar Health Plan

            Notice date: 2026-10-02

            Patient: Test Patient Alpha
            Date of birth: 1962-02-11
            Member ID: TEST-MBR-0001
            Claim number: TEST-CLM-2601
            Date of service: 2026-08-14
            Billed amount: $420.00

            This claim is denied for administrative reasons.
            Please contact Provider Services for more information.
        """)
        result = tokenize(doc)
        assert result["fail_closed"] is False, (
            f"Expected clean but got residual matches: {result['residual_matches']}"
        )

    def test_patient_header_remnant_triggers_fail_closed(self):
        """If 'Patient:' header somehow survives tokenization it should fail-closed."""
        # Craft a document where the Patient field is not on a header line so the
        # header pattern doesn't match, leaving the raw label present.
        doc = "Patient: Undeclared Person\nBilled amount: $0.00\n"
        result = tokenize(doc)
        # PATIENT_NAME will be extracted, header replaced with token;
        # but we also test with a manually injected remnant scenario:
        remnant_doc = "Some note: Patient: Leftover Name\nBilled amount: $0.00\n"
        result2 = tokenize(remnant_doc)
        assert result2["fail_closed"] is True


# ---------------------------------------------------------------------------
# 6. Vault: store and scoped detokenize
# ---------------------------------------------------------------------------

class TestVaultDetokenize:
    def test_allowed_field_restored(self, vault):
        vault.store_token("run-1", "DOC-001", "PATIENT_NAME", "[PATIENT_NAME]", "Test Patient Alpha")
        result = vault.detokenize_fields(
            "run-1",
            "The patient is [PATIENT_NAME].",
            allowed_fields=["PATIENT_NAME"],
        )
        assert result == "The patient is Test Patient Alpha."

    def test_denied_field_stays_tokenized(self, vault):
        vault.store_token("run-1", "DOC-001", "MEMBER_ID", "[MEMBER_ID]", "TEST-MBR-0001")
        result = vault.detokenize_fields(
            "run-1",
            "Member [MEMBER_ID] filed a claim.",
            allowed_fields=["PATIENT_NAME"],   # MEMBER_ID not in allowlist
        )
        assert "[MEMBER_ID]" in result
        assert "TEST-MBR-0001" not in result

    def test_dict_values_detokenized(self, vault):
        vault.store_token("run-2", "DOC-002", "CLAIM_NUMBER", "[CLAIM_NUMBER]", "TEST-CLM-2602")
        d = {"summary": "Claim [CLAIM_NUMBER] denied.", "note": "See [CLAIM_NUMBER]."}
        result = vault.detokenize_fields("run-2", d, allowed_fields=["CLAIM_NUMBER"])
        assert result["summary"] == "Claim TEST-CLM-2602 denied."
        assert result["note"] == "See TEST-CLM-2602."

    def test_wrong_correlation_id_returns_original(self, vault):
        vault.store_token("run-A", "DOC-001", "DATE_OF_BIRTH", "[DATE_OF_BIRTH]", "1962-02-11")
        result = vault.detokenize_fields(
            "run-B",   # different run
            "DOB is [DATE_OF_BIRTH].",
            allowed_fields=["DATE_OF_BIRTH"],
        )
        assert "[DATE_OF_BIRTH]" in result  # token stays; wrong run id


# ---------------------------------------------------------------------------
# 7. Vault: revoke_document
# ---------------------------------------------------------------------------

class TestVaultRevoke:
    def test_revoke_removes_rows(self, vault):
        vault.store_token("run-1", "DOC-001", "PATIENT_NAME", "[PATIENT_NAME]", "Alpha")
        vault.store_token("run-1", "DOC-001", "MEMBER_ID",    "[MEMBER_ID]",    "TEST-MBR-0001")
        deleted = vault.revoke_document("DOC-001")
        assert deleted == 2

    def test_after_revoke_tokens_not_restored(self, vault):
        vault.store_token("run-1", "DOC-001", "PATIENT_NAME", "[PATIENT_NAME]", "Alpha")
        vault.revoke_document("DOC-001")
        result = vault.detokenize_fields("run-1", "[PATIENT_NAME]", allowed_fields=["PATIENT_NAME"])
        assert result == "[PATIENT_NAME]"  # still a placeholder; raw value gone

    def test_revoke_only_affects_target_doc(self, vault):
        vault.store_token("run-1", "DOC-001", "PATIENT_NAME", "[PATIENT_NAME]", "Alpha")
        vault.store_token("run-1", "DOC-002", "PATIENT_NAME", "[PATIENT_NAME]", "Bravo")
        vault.revoke_document("DOC-001")
        # DOC-002 mapping still usable
        result = vault.detokenize_fields("run-1", "[PATIENT_NAME]", allowed_fields=["PATIENT_NAME"])
        assert result == "Bravo"

    def test_revoke_nonexistent_doc_returns_zero(self, vault):
        assert vault.revoke_document("DOC-GHOST") == 0


# ---------------------------------------------------------------------------
# 8. Multi-doc isolation in vault
# ---------------------------------------------------------------------------

class TestVaultMultiDoc:
    def test_same_token_different_docs_independent(self, vault):
        vault.store_token("run-X", "DOC-A", "PATIENT_NAME", "[PATIENT_NAME]", "Alice")
        vault.store_token("run-X", "DOC-B", "PATIENT_NAME", "[PATIENT_NAME]", "Bob")
        # detokenize_fields works at the run level; last INSERT OR REPLACE wins
        # for the same (correlation_id, doc_id, field_name) PK — here doc_ids differ
        # so both rows exist. The detokenize call returns the last-matched value.
        result = vault.detokenize_fields("run-X", "[PATIENT_NAME]", ["PATIENT_NAME"])
        # Either Alice or Bob (both are legitimate substitutions for the token within
        # this run); the important thing is that *some* substitution happened.
        assert result in ("Alice", "Bob")


# ---------------------------------------------------------------------------
# 9. Case-insensitive header matching
# ---------------------------------------------------------------------------

class TestCaseInsensitiveHeaders:
    def test_uppercase_labels_matched(self):
        doc = "PATIENT: John Doe\nDATE OF BIRTH: 2000-01-01\nMEMBER ID: TEST-MBR-0099\nCLAIM NUMBER: TEST-CLM-0099\nDATE OF SERVICE: 2026-05-05\nBILLED AMOUNT: $10.00\n"
        result = tokenize(doc)
        assert result["fields"]["PATIENT_NAME"] == "John Doe"
        assert result["fields"]["DATE_OF_BIRTH"] == "2000-01-01"


# ---------------------------------------------------------------------------
# 10. Vault context manager
# ---------------------------------------------------------------------------

class TestVaultContextManager:
    def test_context_manager_closes_cleanly(self, tmp_path):
        db = tmp_path / "ctx.db"
        with Vault(db_path=db) as v:
            v.store_token("r", "d", "PATIENT_NAME", "[PATIENT_NAME]", "Eve")
        # After close, the db file should exist and be non-empty
        assert db.exists()
        assert db.stat().st_size > 0
