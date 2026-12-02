"""
audit.py – Structured append-only audit log for Mini-Forge.

Every event is a single JSON line written to ``logs/audit.jsonl``.
The schema is intentionally minimal so the eval harness can grep it without
understanding the full pipeline:

    {
        "ts"             : "<ISO-8601 UTC>",
        "correlation_id" : str,
        "doc_id"         : str,
        "step"           : str,   # e.g. "tokenize", "policy_check", "tool_call"
        "details"        : dict   # arbitrary key-value pairs – NO RAW PHI
    }

PHI rule: callers must never pass raw PHI values into ``details``.
Tokenized placeholders (``[PATIENT_NAME]`` etc.) and boolean/numeric
summaries are fine.  Raw names, IDs, dates of birth, and claim numbers
are not.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path – can be monkey-patched in tests
# ---------------------------------------------------------------------------

_ROOT      = Path(__file__).parent.parent
_LOGS_DIR  = _ROOT / "logs"
AUDIT_LOG  = _LOGS_DIR / "audit.jsonl"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def emit(
    correlation_id: str,
    doc_id: str,
    step: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Append one structured event to ``logs/audit.jsonl``.

    Parameters
    ----------
    correlation_id:
        Run-level UUID tying all events for one pipeline execution together.
    doc_id:
        Source document identifier (e.g. ``"DOC-001"``).
    step:
        Short label describing the pipeline step (e.g. ``"tokenize"``,
        ``"policy_check"``, ``"tool_call"``).
    details:
        Arbitrary key-value metadata.  **Must not contain raw PHI.**
        Defaults to an empty dict if omitted.
    """
    record = {
        "ts":             datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "doc_id":         doc_id,
        "step":           step,
        "details":        details or {},
    }

    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.debug("[audit] %s / %s / %s", correlation_id, doc_id, step)
