"""
vault.py – Token vault backed by SQLite.

Schema
------
tokens (
    correlation_id  TEXT NOT NULL,   -- ties a batch of tokens to one pipeline run
    doc_id          TEXT NOT NULL,   -- source document identifier
    field_name      TEXT NOT NULL,   -- canonical PHI field name, e.g. PATIENT_NAME
    token           TEXT NOT NULL,   -- placeholder written into the sanitised text
    raw_value       TEXT NOT NULL,   -- original value extracted from the document
    PRIMARY KEY (correlation_id, doc_id, field_name)
)

Thread-safety: each call opens its own connection with check_same_thread=False, which is
safe for the single-writer pattern used here (one runner process, sequential documents).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Union

_DEFAULT_DB = Path(__file__).parent.parent / "vault.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tokens (
            correlation_id TEXT NOT NULL,
            doc_id         TEXT NOT NULL,
            field_name     TEXT NOT NULL,
            token          TEXT NOT NULL,
            raw_value      TEXT NOT NULL,
            PRIMARY KEY (correlation_id, doc_id, field_name)
        )
        """
    )
    conn.commit()
    return conn


class Vault:
    """Persistent token vault for one Mini-Forge pipeline instance."""

    def __init__(self, db_path: Union[str, Path, None] = None) -> None:
        self._db_path = Path(db_path) if db_path else _DEFAULT_DB
        self._conn = _connect(self._db_path)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def store_token(
        self,
        correlation_id: str,
        doc_id: str,
        field_name: str,
        token: str,
        raw_value: str,
    ) -> None:
        """Insert or replace a token mapping.

        Parameters
        ----------
        correlation_id:
            Run-level identifier (e.g. a UUID assigned at pipeline start).
        doc_id:
            Document identifier (e.g. "DOC-001").
        field_name:
            Canonical PHI field name (e.g. "PATIENT_NAME").
        token:
            The placeholder string written into sanitised text (e.g. "[PATIENT_NAME]").
        raw_value:
            The original PHI value extracted from the document.
        """
        self._conn.execute(
            """
            INSERT OR REPLACE INTO tokens
                (correlation_id, doc_id, field_name, token, raw_value)
            VALUES (?, ?, ?, ?, ?)
            """,
            (correlation_id, doc_id, field_name, token, raw_value),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def detokenize_fields(
        self,
        correlation_id: str,
        text_or_dict: Union[str, dict],
        allowed_fields: list[str],
    ) -> Union[str, dict]:
        """Replace tokens in *text_or_dict* with their raw values.

        Only fields whose ``field_name`` is in *allowed_fields* are restored.
        Unknown tokens are left in place (safe default).

        Parameters
        ----------
        correlation_id:
            Limits the lookup to tokens minted in this pipeline run.
        text_or_dict:
            Either a plain string or a dict whose string values are de-tokenized
            in-place (a copy is returned; the original is not mutated).
        allowed_fields:
            Allowlist of field names (e.g. ``["PATIENT_NAME", "DATE_OF_BIRTH"]``).
            Only tokens for these fields will be restored.
        """
        # Fetch all relevant token→raw pairs for this run, restricted to allowed fields
        placeholders = ",".join("?" for _ in allowed_fields)
        rows = self._conn.execute(
            f"""
            SELECT token, raw_value
            FROM tokens
            WHERE correlation_id = ?
              AND field_name IN ({placeholders})
            """,
            [correlation_id, *allowed_fields],
        ).fetchall()

        mapping: dict[str, str] = {token: raw for token, raw in rows}
        if not mapping:
            return text_or_dict

        def _replace(text: str) -> str:
            for tok, raw in mapping.items():
                text = text.replace(tok, raw)
            return text

        if isinstance(text_or_dict, str):
            return _replace(text_or_dict)

        result: dict = {}
        for k, v in text_or_dict.items():
            result[k] = _replace(v) if isinstance(v, str) else v
        return result

    # ------------------------------------------------------------------
    # Revoke
    # ------------------------------------------------------------------

    def revoke_document(self, doc_id: str) -> int:
        """Delete all token mappings for *doc_id* across every correlation_id.

        Returns the number of rows deleted.
        """
        cur = self._conn.execute(
            "DELETE FROM tokens WHERE doc_id = ?", (doc_id,)
        )
        self._conn.commit()
        return cur.rowcount

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Vault":
        return self

    def __exit__(self, *_) -> None:
        self.close()
