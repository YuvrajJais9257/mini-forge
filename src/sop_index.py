"""
sop_index.py – Load, parse, and search approved SOPs for Mini-Forge.

Loading rules
-------------
- Reads every *.md file found directly inside the ``sops/`` directory.
- Parses the optional YAML front matter block (delimited by ``---`` lines).
- **Strictly skips** any file whose front-matter ``status`` field is not
  exactly ``"approved"`` (case-insensitive).  SOP-110 (status: draft) is
  therefore never indexed and never returned by search.

Index structure (per approved SOP)
-----------------------------------
{
    "sop_id"   : str,          # e.g. "SOP-102"  – parsed from the H1 heading
    "title"    : str,          # full H1 heading text
    "category" : str,          # action keyword from "Action: <keyword>" line
    "carc"     : list[str],    # CARC codes mentioned in the SOP body
    "action"   : str,          # same as category (kept for backward compat)
    "rules"    : list[str],    # numbered action steps as plain strings
    "body"     : str,          # full body text (front matter stripped)
    "filename" : str,          # source filename for debugging
}

search_sop(query)
-----------------
Keyword search over ``sop_id``, ``title``, ``body``, and ``carc``.
Returns a list of result dicts (subset of the index fields, no raw body).
An empty query returns all approved SOPs.
"""

from __future__ import annotations

import re
import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_SOPS_DIR = Path(__file__).parent.parent / "sops"

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_FRONT_MATTER_RE = re.compile(r"^\s*---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_H1_RE           = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_SOP_ID_RE       = re.compile(r"\b(SOP-\d+)\b", re.IGNORECASE)
_ACTION_LINE_RE  = re.compile(r"^Action\s*:\s*(\S+)", re.MULTILINE | re.IGNORECASE)
_CARC_RE         = re.compile(r"\bCARC\s+(\d+)\b", re.IGNORECASE)
_NUMBERED_STEP   = re.compile(r"^\d+\.\s+(.+)$", re.MULTILINE)


def _parse_sop(path: Path) -> Optional[dict]:
    """Parse one SOP markdown file.  Returns None if the file should be skipped."""
    raw = path.read_text(encoding="utf-8")

    # ---- front matter -------------------------------------------------------
    fm_match = _FRONT_MATTER_RE.match(raw)
    front_matter: dict = {}
    if fm_match:
        try:
            front_matter = yaml.safe_load(fm_match.group(1)) or {}
        except yaml.YAMLError as exc:
            logger.warning("YAML parse error in %s: %s – skipping", path.name, exc)
            return None
        body = raw[fm_match.end():]
    else:
        body = raw

    # ---- status gate --------------------------------------------------------
    status = str(front_matter.get("status", "")).strip().lower()
    if status != "approved":
        logger.debug("Skipping %s (status=%r)", path.name, status)
        return None

    # ---- title / sop_id from H1 ---------------------------------------------
    h1_match = _H1_RE.search(body)
    title = h1_match.group(1).strip() if h1_match else path.stem
    sop_id_match = _SOP_ID_RE.search(title)
    sop_id = sop_id_match.group(1).upper() if sop_id_match else path.stem.upper()

    # ---- action keyword -----------------------------------------------------
    action_match = _ACTION_LINE_RE.search(body)
    action = action_match.group(1).strip() if action_match else ""

    # ---- CARC codes ---------------------------------------------------------
    carcs = list(dict.fromkeys(_CARC_RE.findall(body)))   # deduplicated, ordered

    # ---- numbered action rules ----------------------------------------------
    rules = [m.group(1).strip() for m in _NUMBERED_STEP.finditer(body)]

    return {
        "sop_id":   sop_id,
        "title":    title,
        "category": action,
        "action":   action,
        "carc":     carcs,
        "rules":    rules,
        "body":     body.strip(),
        "filename": path.name,
    }


# ---------------------------------------------------------------------------
# Index (loaded once at import time)
# ---------------------------------------------------------------------------

class SOPIndex:
    """In-memory index of approved SOPs.

    Call ``reload()`` to re-read the sops directory (useful in tests).
    """

    def __init__(self, sops_dir: Path = _SOPS_DIR) -> None:
        self._sops_dir = sops_dir
        self._index: list[dict] = []
        self.reload()

    def reload(self) -> None:
        """(Re-)load all SOPs from disk."""
        loaded: list[dict] = []
        skipped: list[str] = []
        if not self._sops_dir.is_dir():
            logger.warning("SOPs directory not found: %s", self._sops_dir)
            self._index = []
            return
        for path in sorted(self._sops_dir.glob("*.md")):
            entry = _parse_sop(path)
            if entry is None:
                skipped.append(path.name)
            else:
                loaded.append(entry)
        self._index = loaded
        logger.info(
            "SOPIndex loaded %d approved SOP(s); skipped %d non-approved: %s",
            len(loaded),
            len(skipped),
            skipped or "none",
        )

    def search(self, query: str) -> list[dict]:
        """Return approved SOPs whose content matches *query*.

        Matching is case-insensitive keyword search across ``sop_id``,
        ``title``, ``body``, and ``carc`` codes.  An empty *query* returns
        all approved SOPs.

        Each result dict contains: sop_id, title, category, action, carc,
        rules (but NOT the full body, to keep response payloads compact).
        """
        terms = [t.strip().lower() for t in query.split() if t.strip()]

        results: list[dict] = []
        for entry in self._index:
            # Build a single searchable text blob for this SOP
            searchable = " ".join([
                entry["sop_id"],
                entry["title"],
                entry["body"],
                " ".join(entry["carc"]),
            ]).lower()

            if not terms or all(term in searchable for term in terms):
                results.append({
                    "sop_id":   entry["sop_id"],
                    "title":    entry["title"],
                    "category": entry["category"],
                    "action":   entry["action"],
                    "carc":     entry["carc"],
                    "rules":    entry["rules"],
                })

        return results

    @property
    def all_sop_ids(self) -> list[str]:
        """IDs of every indexed (approved) SOP."""
        return [e["sop_id"] for e in self._index]


# ---------------------------------------------------------------------------
# Module-level singleton + public function
# ---------------------------------------------------------------------------

_default_index: Optional[SOPIndex] = None


def _get_index() -> SOPIndex:
    global _default_index
    if _default_index is None:
        _default_index = SOPIndex()
    return _default_index


def search_sop(query: str) -> list[dict]:
    """Tool function: search approved SOPs by keyword query.

    Parameters
    ----------
    query:
        Free-text keywords (e.g. ``"authorization CARC 197"``).  Pass an
        empty string to retrieve all approved SOPs.

    Returns
    -------
    list of dicts, each containing:
        sop_id, title, category, action, carc (list), rules (list)

    SOP-110 and any other non-approved SOPs are **never** returned.
    """
    return _get_index().search(query)
