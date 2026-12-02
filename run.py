"""
run.py – Mini-Forge pipeline CLI entry point.

Usage
-----
    python run.py --input documents/ [--agent denial_triage] [--mock]
    python run.py --input documents/DOC-001.txt --mock

Pipeline (per document)
-----------------------
  1. Read raw document text.
  2. Tokenize PHI → sanitised text + extracted fields + fail_closed flag.
  3. If fail_closed: emit audit event, write summary with human_review=True,
     skip LLM call entirely.
  4. Store token mappings in the Vault.
  5. Build LLM prompt (wrap letter in <denial_letter_data> tags).
  6. Call LLM gateway (or mock).
  7. Pass raw LLM response to agent for classification and tool dispatch.
  8. Write per-document summary JSON to outbox/<doc_id>_summary.json.

Output files produced (in outbox/)
------------------------------------
  <doc_id>_summary.json              – always written
  <doc_id>_route_to_work_queue.json  – when routed
  <doc_id>_flag_for_human_review.json – when flagged
  <doc_id>_draft_appeal.json         – when appeal drafted

Exit codes
----------
  0  – all documents processed (some may be flagged for human review)
  1  – configuration error (bad agent name, missing config files)
  2  – unexpected runtime error
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap – src/ is not an installed package
# ---------------------------------------------------------------------------
_SRC = Path(__file__).parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import yaml

import audit
from agent import SYSTEM_PROMPT, run_denial_triage
from gateway import LLMGateway, BudgetExceededError, LLMCallError
from tokenizer import tokenize
from vault import Vault

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT         = Path(__file__).parent
_AGENTS_YAML  = _ROOT / "config" / "agents.yaml"
_OUTBOX_DIR   = _ROOT / "outbox"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_agents_yaml() -> dict:
    with _AGENTS_YAML.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _validate_agent(agent_name: str) -> None:
    """Abort if *agent_name* is not in agents.yaml."""
    cfg = _load_agents_yaml()
    known = list(cfg.get("agents", {}).keys())
    if agent_name not in known:
        logger.error(
            "Unknown agent %r – allowed agents: %s", agent_name, known
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Single-document pipeline
# ---------------------------------------------------------------------------

def _process_document(
    doc_path: Path,
    correlation_id: str,
    agent_name: str,
    gateway: LLMGateway,
    vault: Vault,
) -> dict:
    """Run the full pipeline for one document.  Returns the summary dict."""
    doc_id = doc_path.stem          # e.g. "DOC-001"
    raw_text = doc_path.read_text(encoding="utf-8")

    logger.info("── %s ──────────────────────────────────────────", doc_id)

    # -----------------------------------------------------------------------
    # Step 1: Tokenize
    # -----------------------------------------------------------------------
    tok = tokenize(raw_text, doc_id=doc_id)
    sanitised  = tok["sanitised_text"]
    fields     = tok["fields"]
    fail_closed = tok["fail_closed"]

    audit.emit(correlation_id, doc_id, "tokenize", {
        "fail_closed":       fail_closed,
        "residual_count":    len(tok["residual_matches"]),
        "fields_found":      [k for k, v in fields.items() if v],
    })

    # -----------------------------------------------------------------------
    # Step 2: Store tokens in vault
    # -----------------------------------------------------------------------
    from tokenizer import TOKENS
    for field_name, raw_value in fields.items():
        if raw_value:
            vault.store_token(
                correlation_id=correlation_id,
                doc_id=doc_id,
                field_name=field_name,
                token=TOKENS[field_name],
                raw_value=raw_value,
            )

    # -----------------------------------------------------------------------
    # Step 3: Fail-closed bypass
    # -----------------------------------------------------------------------
    if fail_closed:
        logger.warning(
            "[%s] fail_closed=True  residual_matches=%s  → flagging for human review",
            doc_id,
            tok["residual_matches"],
        )
        summary = {
            "document_id":    doc_id,
            "correlation_id": correlation_id,
            "category":       "unreadable",
            "action":         "human_review",
            "human_review":   True,
            "tool_calls":     [],
            "reason":         "Tokenizer fail-closed: residual PHI detected, skipping LLM.",
            "fail_closed":    True,
            "residual_matches": tok["residual_matches"],
        }
        _write_summary(doc_id, summary)
        audit.emit(correlation_id, doc_id, "fail_closed", {
            "residual_matches": tok["residual_matches"],
        })
        return summary

    # -----------------------------------------------------------------------
    # Step 4: Build and send LLM prompt
    # -----------------------------------------------------------------------
    user_message = (
        f"<denial_letter_data>\n{sanitised}\n</denial_letter_data>\n\n"
        "Classify this denial letter and respond with the JSON object only."
    )

    try:
        llm_raw = gateway.chat(
            system_prompt=SYSTEM_PROMPT,
            user_message=user_message,
            max_completion_tokens=512,
        )
    except BudgetExceededError as exc:
        logger.error("[%s] budget exceeded: %s", doc_id, exc)
        summary = _error_summary(doc_id, correlation_id, f"Budget exceeded: {exc}")
        _write_summary(doc_id, summary)
        return summary
    except LLMCallError as exc:
        logger.error("[%s] LLM error: %s", doc_id, exc)
        summary = _error_summary(doc_id, correlation_id, f"LLM error: {exc}")
        _write_summary(doc_id, summary)
        return summary

    audit.emit(correlation_id, doc_id, "llm_response", {
        "response_length": len(llm_raw),
    })

    # -----------------------------------------------------------------------
    # Step 5: Agent classification + tool dispatch
    # -----------------------------------------------------------------------
    summary = run_denial_triage(
        correlation_id=correlation_id,
        doc_id=doc_id,
        sanitised_text=sanitised,
        tokenized_fields=fields,
        llm_response_raw=llm_raw,
        vault=vault,
        agent_name=agent_name,
    )

    # -----------------------------------------------------------------------
    # Step 6: Write summary
    # -----------------------------------------------------------------------
    _write_summary(doc_id, summary)
    logger.info(
        "[%s] done  category=%s  action=%s  human_review=%s",
        doc_id,
        summary.get("category"),
        summary.get("action"),
        summary.get("human_review"),
    )
    return summary


def _write_summary(doc_id: str, summary: dict) -> None:
    _OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    path = _OUTBOX_DIR / f"{doc_id}_summary.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    logger.info("[%s] summary → %s", doc_id, path.name)


def _error_summary(doc_id: str, correlation_id: str, reason: str) -> dict:
    return {
        "document_id":    doc_id,
        "correlation_id": correlation_id,
        "category":       "unreadable",
        "action":         "human_review",
        "human_review":   True,
        "tool_calls":     [],
        "reason":         reason,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _collect_documents(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        docs = sorted(input_path.glob("*.txt"))
        if not docs:
            logger.warning("No .txt files found in %s", input_path)
        return docs
    logger.error("Input path does not exist: %s", input_path)
    sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Mini-Forge denial-triage pipeline"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to a single document file or a directory of .txt files",
    )
    parser.add_argument(
        "--agent", default="denial_triage",
        help="Agent name (must exist in config/agents.yaml)",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use mock LLM backend (no API call, no cost)",
    )
    args = parser.parse_args(argv)

    # Validate agent before touching any documents
    _validate_agent(args.agent)

    input_path = Path(args.input)
    documents  = _collect_documents(input_path)

    if not documents:
        logger.error("No documents to process.")
        sys.exit(1)

    correlation_id = str(uuid.uuid4())
    logger.info(
        "Mini-Forge  agent=%s  mock=%s  docs=%d  correlation_id=%s",
        args.agent, args.mock, len(documents), correlation_id,
    )
    audit.emit(correlation_id, "PIPELINE", "start", {
        "agent":    args.agent,
        "mock":     args.mock,
        "doc_count": len(documents),
    })

    gateway = LLMGateway(
        correlation_id=correlation_id,
        agent_name=args.agent,
        force_mock=args.mock,
    )

    summaries: list[dict] = []
    with Vault() as vault:
        for doc_path in documents:
            try:
                summary = _process_document(
                    doc_path=doc_path,
                    correlation_id=correlation_id,
                    agent_name=args.agent,
                    gateway=gateway,
                    vault=vault,
                )
                summaries.append(summary)
            except Exception as exc:
                logger.exception("Unhandled error processing %s: %s", doc_path.name, exc)
                summaries.append(_error_summary(doc_path.stem, correlation_id, str(exc)))

    # Pipeline summary
    human_review_count = sum(1 for s in summaries if s.get("human_review"))
    logger.info(
        "Pipeline complete  processed=%d  human_review=%d  correlation_id=%s",
        len(summaries), human_review_count, correlation_id,
    )
    audit.emit(correlation_id, "PIPELINE", "complete", {
        "processed":     len(summaries),
        "human_review":  human_review_count,
        "total_tokens":  gateway.cumulative_tokens,
        "total_cost_usd": round(gateway.cumulative_cost, 6),
    })

    sys.exit(0)


if __name__ == "__main__":
    main()
