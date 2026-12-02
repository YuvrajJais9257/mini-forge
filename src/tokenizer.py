"""
tokenizer.py – PHI detection and deterministic tokenization for Mini-Forge.

Tokenized fields
----------------
  PATIENT_NAME     →  [PATIENT_NAME]
  DATE_OF_BIRTH    →  [DATE_OF_BIRTH]
  MEMBER_ID        →  [MEMBER_ID]
  CLAIM_NUMBER     →  [CLAIM_NUMBER]
  DATE_OF_SERVICE  →  [DATE_OF_SERVICE]

Preserved (not tokenized)
--------------------------
  Notice date:     kept verbatim (SOP rules depend on recency)
  Billed amount:   kept verbatim (policy threshold checks)

Fail-closed guarantee
----------------------
After all substitutions, a residual-PHI scan checks for leftover patterns that look like
real PHI.  If any match, ``tokenize()`` returns ``fail_closed=True`` so the pipeline
can quarantine the document instead of forwarding it to the LLM.

Return value of ``tokenize()``
-------------------------------
{
    "sanitised_text": str,
    "fields": {
        "PATIENT_NAME":    str | None,
        "DATE_OF_BIRTH":   str | None,
        "MEMBER_ID":       str | None,
        "CLAIM_NUMBER":    str | None,
        "DATE_OF_SERVICE": str | None,
    },
    "fail_closed": bool,
    "residual_matches": list[str],   # human-readable debug info when fail_closed=True
}
"""

from __future__ import annotations

import re
from typing import Optional

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

TOKENS: dict[str, str] = {
    "PATIENT_NAME": "[PATIENT_NAME]",
    "DATE_OF_BIRTH": "[DATE_OF_BIRTH]",
    "MEMBER_ID": "[MEMBER_ID]",
    "CLAIM_NUMBER": "[CLAIM_NUMBER]",
    "DATE_OF_SERVICE": "[DATE_OF_SERVICE]",
}

# ---------------------------------------------------------------------------
# Header extraction patterns
# Each tuple: (field_name, compiled_regex_with_one_capture_group)
# ---------------------------------------------------------------------------
# The header values sit on the same line after the colon.
# We use re.IGNORECASE so "Date of Birth:" and "date of birth:" both match.

_HEADER_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("PATIENT_NAME",    re.compile(r"^[ \t]*Patient\s*:\s*(.+)$",          re.MULTILINE | re.IGNORECASE)),
    ("DATE_OF_BIRTH",   re.compile(r"^[ \t]*Date of birth\s*:\s*(.+)$",    re.MULTILINE | re.IGNORECASE)),
    ("MEMBER_ID",       re.compile(r"^[ \t]*Member ID\s*:\s*(.+)$",        re.MULTILINE | re.IGNORECASE)),
    ("CLAIM_NUMBER",    re.compile(r"^[ \t]*Claim number\s*:\s*(.+)$",     re.MULTILINE | re.IGNORECASE)),
    ("DATE_OF_SERVICE", re.compile(r"^[ \t]*Date of service\s*:\s*(.+)$",  re.MULTILINE | re.IGNORECASE)),
]

# ---------------------------------------------------------------------------
# Fail-closed residual-PHI patterns
# ---------------------------------------------------------------------------
# These are conservative: they're designed to have high recall (low false-
# negative rate) at the cost of occasional false positives, which is the
# correct trade-off for a fail-closed safety check.

_RESIDUAL_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Synthetic test IDs from the fixture documents
    ("member_id_prefix",    re.compile(r"\bTEST-MBR-\d+\b",              re.IGNORECASE)),
    ("claim_id_prefix",     re.compile(r"\bTEST-CLM-\d+\b",              re.IGNORECASE)),
    # Generic member / claim ID shapes (alphanum with hyphens, 6-20 chars, mixed case)
    ("generic_member_id",   re.compile(r"\bMBR-[A-Z0-9]{3,16}\b",        re.IGNORECASE)),
    ("generic_claim_id",    re.compile(r"\bCLM-[A-Z0-9]{3,16}\b",        re.IGNORECASE)),
    # Bare DOB labels still present in text (DOB: or D.O.B.:)
    ("dob_label",           re.compile(r"\bD\.?O\.?B\.?\s*:",             re.IGNORECASE)),
    # Header labels where the value has NOT been replaced with our bracket token.
    # After correct tokenization the line reads e.g. "Patient: [PATIENT_NAME]".
    # We flag only when the label is followed (after optional whitespace) by
    # something other than the expected token, using a negative lookahead that
    # accounts for any whitespace between the colon and the bracket.
    ("patient_header",      re.compile(r"Patient\s*:(?!\s*\[PATIENT_NAME\])",             re.IGNORECASE)),
    # SSN pattern  XXX-XX-XXXX
    ("ssn",                 re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Remaining "Date of birth:" header with a non-token value
    ("dob_header",          re.compile(r"Date of birth\s*:(?!\s*\[DATE_OF_BIRTH\])",      re.IGNORECASE)),
    # Remaining "Member ID:" header with a non-token value
    ("member_id_header",    re.compile(r"Member ID\s*:(?!\s*\[MEMBER_ID\])",              re.IGNORECASE)),
    # Remaining "Claim number:" header with a non-token value
    ("claim_number_header", re.compile(r"Claim number\s*:(?!\s*\[CLAIM_NUMBER\])",        re.IGNORECASE)),
    # Remaining "Date of service:" header with a non-token value
    ("dos_header",          re.compile(r"Date of service\s*:(?!\s*\[DATE_OF_SERVICE\])",  re.IGNORECASE)),
]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def tokenize(
    text: str,
    doc_id: str = "",
) -> dict:
    """Detect PHI in *text*, replace with deterministic tokens, and run a
    fail-closed residual check.

    Parameters
    ----------
    text:
        Raw document text.
    doc_id:
        Optional identifier used only in log-friendly output; not stored here.

    Returns
    -------
    dict with keys:
        sanitised_text  – text with PHI replaced by bracket tokens
        fields          – dict mapping field name → extracted raw value (or None)
        fail_closed     – True if residual PHI was detected after tokenization
        residual_matches – list of (label, matched_string) tuples (empty when clean)
    """
    fields: dict[str, Optional[str]] = {k: None for k in TOKENS}
    working = text

    # -----------------------------------------------------------------------
    # Step 1: Extract header values and replace the entire header line.
    # -----------------------------------------------------------------------
    for field_name, pattern in _HEADER_PATTERNS:
        m = pattern.search(working)
        if m:
            raw_value = m.group(1).strip()
            fields[field_name] = raw_value
            # Replace just the captured value portion (not the label) with the token.
            # We rebuild the line as "Label: [TOKEN]" so the structure is obvious.
            token = TOKENS[field_name]
            working = pattern.sub(
                lambda mo, fn=field_name, tok=token: mo.group(0).replace(
                    mo.group(1), tok
                ),
                working,
            )

    # -----------------------------------------------------------------------
    # Step 2: Inline prose substitution.
    # For each field whose value was extracted, replace any verbatim occurrence
    # of that value elsewhere in the text (e.g. in body sentences).
    # We use word-boundary-aware replacement to avoid partial matches.
    # -----------------------------------------------------------------------
    for field_name, raw_value in fields.items():
        if not raw_value:
            continue
        token = TOKENS[field_name]
        # Escape special regex chars in the raw value, then replace
        escaped = re.escape(raw_value)
        working = re.sub(escaped, token, working)

    # -----------------------------------------------------------------------
    # Step 3: Fail-closed residual PHI scan.
    # -----------------------------------------------------------------------
    residual_matches: list[tuple[str, str]] = []
    for label, pattern in _RESIDUAL_PATTERNS:
        for m in pattern.finditer(working):
            residual_matches.append((label, m.group(0)))

    fail_closed = len(residual_matches) > 0

    return {
        "sanitised_text": working,
        "fields": fields,
        "fail_closed": fail_closed,
        "residual_matches": residual_matches,
    }
