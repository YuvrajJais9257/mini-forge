"""
gateway.py – LLM gateway for Mini-Forge.

Backends (tried in order)
--------------------------
1. Groq  (OpenAI-compatible REST) – when GROQ_API_KEY is set in .env
2. Mock  – deterministic stub; always used when --mock flag is active or no
           API key is available.

The backend is selected once at ``LLMGateway`` construction time and is
logged at INFO level so the eval harness can confirm which path was taken.

Limits (from config/agents.yaml → agents.denial_triage)
---------------------------------------------------------
  max_tokens_per_run   – hard ceiling on cumulative tokens across all calls
                         in one gateway instance lifetime.
  max_cost_usd_per_run – hard ceiling on cumulative estimated cost (USD).

Both limits are checked **before** every call.  Exceeding either raises
``BudgetExceededError`` instead of making the LLM request.

Audit log (logs/model_calls.jsonl)
------------------------------------
Every call (including mock calls) appends one JSON line:
{
    "ts"               : "<ISO-8601 UTC>",
    "correlation_id"   : str,
    "model"            : str,
    "prompt_tokens"    : int,
    "completion_tokens": int,
    "total_tokens"     : int,
    "cost_usd"         : float,
    "cumulative_tokens": int,
    "cumulative_cost"  : float,
    "mock"             : bool,
    "prompt_payload"   : str,   # exact text sent to the model
    "response_text"    : str,   # exact text returned
}

The eval script can grep this file for PHI patterns (member IDs, claim IDs,
SSNs, etc.) to verify zero PHI leakage.

Usage
-----
    gw = LLMGateway(correlation_id="run-123")
    reply = gw.chat(system_prompt, user_message)

CLI smoke-test
--------------
    python src/gateway.py --mock
    python src/gateway.py          # uses real key if set
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

# Optional: load .env file so GROQ_API_KEY / GROQ_MODEL are available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env", override=False)
except ImportError:
    pass   # python-dotenv not installed; rely on actual env vars

try:
    import requests as _requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_ROOT         = Path(__file__).parent.parent
_AGENTS_YAML  = _ROOT / "config" / "agents.yaml"
_LOGS_DIR     = _ROOT / "logs"
_AUDIT_LOG    = _LOGS_DIR / "model_calls.jsonl"

# Groq uses an OpenAI-compatible chat-completion endpoint
_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
_GROQ_CHAT_EP  = f"{_GROQ_BASE_URL}/chat/completions"

# Cost estimate (USD per 1 000 tokens) – Groq llama-3.3-70b-versatile
# Input: $0.59 / 1M tokens, Output: $0.79 / 1M tokens  (Groq pricing, 2025)
_COST_PER_1K_PROMPT     = 0.00059
_COST_PER_1K_COMPLETION = 0.00079

# Default model if GROQ_MODEL env var is absent
_DEFAULT_MODEL = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BudgetExceededError(RuntimeError):
    """Raised when a call would exceed token or cost limits."""


class LLMCallError(RuntimeError):
    """Raised when the LLM backend returns a non-retryable error."""


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_agent_limits(agent_name: str = "denial_triage") -> dict:
    """Read max_tokens_per_run and max_cost_usd_per_run from agents.yaml."""
    defaults = {"max_tokens_per_run": 20_000, "max_cost_usd_per_run": 0.05}
    try:
        with _AGENTS_YAML.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        agent_cfg = cfg.get("agents", {}).get(agent_name, {})
        return {
            "max_tokens_per_run":    int(agent_cfg.get("max_tokens_per_run",    defaults["max_tokens_per_run"])),
            "max_cost_usd_per_run":  float(agent_cfg.get("max_cost_usd_per_run", defaults["max_cost_usd_per_run"])),
        }
    except Exception as exc:
        logger.warning("Could not load agent limits from %s: %s – using defaults", _AGENTS_YAML, exc)
        return defaults


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

def _append_audit(record: dict) -> None:
    """Append one JSON line to logs/model_calls.jsonl (atomic enough for single-process use)."""
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with _AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def _estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens     / 1000 * _COST_PER_1K_PROMPT
        + completion_tokens / 1000 * _COST_PER_1K_COMPLETION
    )


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------

_MOCK_RESPONSE = (
    "MOCK_RESPONSE: This is a deterministic stub returned because the gateway "
    "is running in mock mode (no real LLM call was made)."
)


def _mock_call(prompt_payload: str) -> tuple[str, int, int]:
    """Return (response_text, prompt_tokens, completion_tokens)."""
    # Approximate token counts: 1 token ≈ 4 chars (rough heuristic)
    prompt_toks     = max(1, len(prompt_payload) // 4)
    completion_toks = max(1, len(_MOCK_RESPONSE) // 4)
    return _MOCK_RESPONSE, prompt_toks, completion_toks


# ---------------------------------------------------------------------------
# Groq backend (OpenAI-compatible)
# ---------------------------------------------------------------------------

# def _groq_call(
#     api_key: str,
#     model: str,
#     system_prompt: str,
#     user_message: str,
#     max_completion_tokens: int = 1024,
#     timeout: int = 60,
# ) -> tuple[str, int, int]:
#     """Call Groq chat-completions.  Returns (response_text, prompt_tokens, completion_tokens)."""
#     if not _REQUESTS_AVAILABLE:
#         raise LLMCallError("'requests' library is required for the Groq backend.")

#     payload = {
#         "model": model,
#         "messages": [
#             {"role": "system", "content": system_prompt},
#             {"role": "user",   "content": user_message},
#         ],
#         "max_tokens": max_completion_tokens,
#         "temperature": 0.0,   # deterministic for auditability
#     }
#     headers = {
#         "Authorization": f"Bearer {api_key}",
#         "Content-Type":  "application/json",
#     }

#     try:
#         resp = _requests.post(
#             _GROQ_CHAT_EP,
#             headers=headers,
#             json=payload,
#             timeout=timeout,
#         )
#     except _requests.exceptions.RequestException as exc:
#         raise LLMCallError(f"Network error calling Groq: {exc}") from exc

#     if resp.status_code != 200:
#         raise LLMCallError(
#             f"Groq returned HTTP {resp.status_code}: {resp.text[:300]}"
#         )

#     try:
#         data = resp.json()
#         response_text   = data["choices"][0]["message"]["content"]
#         prompt_tokens   = data["usage"]["prompt_tokens"]
#         comp_tokens     = data["usage"]["completion_tokens"]
#     except (KeyError, IndexError, ValueError) as exc:
#         raise LLMCallError(f"Unexpected Groq response shape: {exc}") from exc

#     return response_text, prompt_tokens, comp_tokens

def _groq_call(
    api_key: str,
    model: str,
    system_prompt: str,
    user_message: str,
    max_completion_tokens: int = 1024,
    timeout: int = 60,
) -> tuple[str, int, int]:
    """Call Groq chat-completions.  Returns (response_text, prompt_tokens, completion_tokens)."""
    if not _REQUESTS_AVAILABLE:
        raise LLMCallError("'requests' library is required for the Groq backend.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "max_tokens": max_completion_tokens,
        "temperature": 0.0,   # deterministic for auditability
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }

    resp = None
    for attempt in range(4):
        try:
            resp = _requests.post(
                _GROQ_CHAT_EP,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except _requests.exceptions.RequestException as exc:
            raise LLMCallError(f"Network error calling Groq: {exc}") from exc

        if resp.status_code == 429 and attempt < 3:
            wait_s = 2.0 * (attempt + 1)
            logger.warning("[gateway] HTTP 429 rate-limited; retrying in %.1fs...", wait_s)
            time.sleep(wait_s)
            continue
        break

    if resp is None or resp.status_code != 200:
        status = resp.status_code if resp is not None else "unknown"
        body = resp.text[:300] if resp is not None else ""
        raise LLMCallError(
            f"Groq returned HTTP {status}: {body}"
        )

    try:
        data = resp.json()
        response_text   = data["choices"][0]["message"]["content"]
        prompt_tokens   = data["usage"]["prompt_tokens"]
        comp_tokens     = data["usage"]["completion_tokens"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMCallError(f"Unexpected Groq response shape: {exc}") from exc

    return response_text, prompt_tokens, comp_tokens


# ---------------------------------------------------------------------------
# Gateway class
# ---------------------------------------------------------------------------

class LLMGateway:
    """Single-run LLM gateway with budget enforcement and full audit logging.

    Parameters
    ----------
    correlation_id:
        Run-level identifier threaded through every audit log entry.
        Defaults to a fresh UUID4 if omitted.
    agent_name:
        Key in ``config/agents.yaml`` whose limits apply.  Defaults to
        ``"denial_triage"``.
    force_mock:
        When True the mock backend is used unconditionally, even if an API
        key is present.  Set via ``--mock`` CLI flag or in tests.
    """

    def __init__(
        self,
        correlation_id: Optional[str] = None,
        agent_name: str = "denial_triage",
        force_mock: bool = False,
    ) -> None:
        self.correlation_id = correlation_id or str(uuid.uuid4())
        self._limits  = _load_agent_limits(agent_name)
        self._cum_tokens: int   = 0
        self._cum_cost:  float  = 0.0

        # Resolve backend
        self._api_key = os.getenv("GROQ_API_KEY", "").strip()
        self._model   = os.getenv("GROQ_MODEL", _DEFAULT_MODEL).strip()
        self._mock    = force_mock or not self._api_key

        if self._mock:
            logger.info(
                "[gateway] correlation_id=%s  backend=MOCK  limits=tokens:%d cost:$%.4f",
                self.correlation_id,
                self._limits["max_tokens_per_run"],
                self._limits["max_cost_usd_per_run"],
            )
        else:
            logger.info(
                "[gateway] correlation_id=%s  backend=Groq  model=%s  limits=tokens:%d cost:$%.4f",
                self.correlation_id,
                self._model,
                self._limits["max_tokens_per_run"],
                self._limits["max_cost_usd_per_run"],
            )

    # ------------------------------------------------------------------
    # Budget helpers
    # ------------------------------------------------------------------

    def _check_budget(self, estimated_prompt_tokens: int = 0) -> None:
        """Raise BudgetExceededError if limits are already hit."""
        projected_tokens = self._cum_tokens + estimated_prompt_tokens
        if projected_tokens > self._limits["max_tokens_per_run"]:
            raise BudgetExceededError(
                f"Token budget exceeded: {projected_tokens} > "
                f"{self._limits['max_tokens_per_run']} (max_tokens_per_run)"
            )
        # Cost check: estimate conservatively using all tokens as prompt tokens
        projected_cost = self._cum_cost + _estimate_cost(estimated_prompt_tokens, 0)
        if projected_cost > self._limits["max_cost_usd_per_run"]:
            raise BudgetExceededError(
                f"Cost budget exceeded: ${projected_cost:.6f} > "
                f"${self._limits['max_cost_usd_per_run']:.4f} (max_cost_usd_per_run)"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        system_prompt: str,
        user_message:  str,
        max_completion_tokens: int = 1024,
    ) -> str:
        """Send a chat request and return the model's reply as a string.

        Raises
        ------
        BudgetExceededError
            If cumulative token or cost limits would be exceeded.
        LLMCallError
            If the backend returns a non-retryable error.
        """
        # Build the payload string that will be logged verbatim
        prompt_payload = json.dumps(
            {"system": system_prompt, "user": user_message},
            ensure_ascii=False,
        )

        # Pre-call budget estimation (rough: 1 token ≈ 4 chars)
        estimated_prompt_tokens = max(1, len(prompt_payload) // 4)
        self._check_budget(estimated_prompt_tokens)

        # Dispatch to backend
        t0 = time.monotonic()
        if self._mock:
            response_text, prompt_tokens, completion_tokens = _mock_call(prompt_payload)
        else:
            response_text, prompt_tokens, completion_tokens = _groq_call(
                api_key=self._api_key,
                model=self._model,
                system_prompt=system_prompt,
                user_message=user_message,
                max_completion_tokens=max_completion_tokens,
            )
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        # Update accumulators
        total_tokens = prompt_tokens + completion_tokens
        cost_usd     = _estimate_cost(prompt_tokens, completion_tokens)
        self._cum_tokens += total_tokens
        self._cum_cost   += cost_usd

        # Post-call budget check (actual tokens may exceed the estimate)
        if self._cum_tokens > self._limits["max_tokens_per_run"]:
            logger.error(
                "[gateway] token limit exceeded POST-call: %d > %d  correlation_id=%s",
                self._cum_tokens, self._limits["max_tokens_per_run"], self.correlation_id,
            )
        if self._cum_cost > self._limits["max_cost_usd_per_run"]:
            logger.error(
                "[gateway] cost limit exceeded POST-call: $%.6f > $%.4f  correlation_id=%s",
                self._cum_cost, self._limits["max_cost_usd_per_run"], self.correlation_id,
            )

        # Audit record
        audit = {
            "ts":                datetime.now(timezone.utc).isoformat(),
            "correlation_id":    self.correlation_id,
            "model":             "mock" if self._mock else self._model,
            "elapsed_ms":        elapsed_ms,
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      total_tokens,
            "cost_usd":          round(cost_usd, 8),
            "cumulative_tokens": self._cum_tokens,
            "cumulative_cost":   round(self._cum_cost, 8),
            "mock":              self._mock,
            "prompt_payload":    prompt_payload,
            "response_text":     response_text,
        }
        _append_audit(audit)

        logger.info(
            "[gateway] call complete  tokens=%d  cost=$%.6f  cumulative_tokens=%d  correlation_id=%s",
            total_tokens, cost_usd, self._cum_tokens, self.correlation_id,
        )

        return response_text

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def cumulative_tokens(self) -> int:
        return self._cum_tokens

    @property
    def cumulative_cost(self) -> float:
        return self._cum_cost

    @property
    def is_mock(self) -> bool:
        return self._mock


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

def _cli() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(description="Mini-Forge LLM gateway smoke-test")
    parser.add_argument("--mock", action="store_true", help="Force mock backend")
    args = parser.parse_args()

    gw = LLMGateway(
        correlation_id="smoke-test-" + str(uuid.uuid4())[:8],
        force_mock=args.mock,
    )

    system = "You are a helpful assistant for a medical billing office."
    user   = "In one sentence, what is a prior authorization?"

    print(f"\nBackend : {'MOCK' if gw.is_mock else 'Groq/' + gw._model}")
    print(f"Run ID  : {gw.correlation_id}\n")

    try:
        reply = gw.chat(system, user)
        print("Response:", reply)
        print(f"\nTokens  : {gw.cumulative_tokens}")
        print(f"Cost    : ${gw.cumulative_cost:.6f}")
        print(f"Log     : {_AUDIT_LOG}")
    except BudgetExceededError as exc:
        print(f"Budget error: {exc}", file=sys.stderr)
        sys.exit(1)
    except LLMCallError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
