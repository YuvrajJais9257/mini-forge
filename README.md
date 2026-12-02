# Mini-Forge — PHI-Safe Denial Triage Pipeline

An unattended Python batch-processing backend that triages payer denial letters against an approved SOP library while enforcing strict data-isolation boundaries, deny-by-default policy checks, and deterministic audit logging.

---

## Architecture Overview

Mini-Forge is built as a modular, unattended CLI pipeline (`run.py`) rather than an interactive assistant. Raw documents enter at the edge, sensitive identifiers are isolated in a local SQLite vault before any external model call, and downstream actions are gated by a Python policy engine.

```text
documents/*.txt
       │
       ▼
┌─────────────────────┐      ┌──────────────────────┐
│  PHI Tokenizer      │─────▶│  SQLite Token Vault  │
│  (2-Pass + Regex)   │      │  (vault.db)          │
└──────────┬──────────┘      └──────────┬───────────┘
           │                            │
     [Fail-Closed Gate]                 │ (Scoped field unlock
     (Residual PHI? ──▶ Human Review)   │  only on allowed actions)
           │                            │
           ▼                            ▼
┌─────────────────────┐      ┌──────────────────────┐
│  Model Gateway      │─────▶│  Policy Engine       │
│  (Budget & Logging) │      │  (Deny-by-Default)   │
└──────────┬──────────┘      └──────────┬───────────┘
           │                            │
           ▼                            ▼
┌─────────────────────┐      ┌──────────────────────┐
│  Approved SOP Index │      │  Outbox & Audit Log  │
│  (status: approved) │      │  (outbox/, audit.jsonl)
└─────────────────────┘      └──────────────────────┘
```

### Core Modules

- **`src/vault.py` & `src/tokenizer.py`**: Two-pass PHI redaction (structured header extraction + full-body case-insensitive sweep and regex fallback) backed by a SQLite store keyed by `correlation_id`. Includes a fail-closed post-redaction scanner that halts LLM execution and routes to human review if residual PHI patterns are detected.
- **`src/sop_index.py`**: Parses YAML front matter from `sops/*.md` and indexes **only** documents where `status == "approved"`, filtering out draft rules (`SOP-110`).
- **`src/gateway.py`**: Single outbound model wrapper enforcing per-run token and USD cost limits from `config/agents.yaml` and recording full request/response payloads to `logs/model_calls.jsonl`.
- **`src/policy.py`**: Deny-by-default authorization layer evaluating `config/policies.yaml` in Python prior to tool execution. Enforces conditional rules (e.g., `billed_amount_max: 5000` on `draft_appeal`) and performs scoped de-tokenization strictly for the fields permitted by that tool.
- **`src/audit.py`**: Structured JSON-lines logger (`logs/audit.jsonl`) correlating every pipeline stage (`tokenize`, `model_call`, `policy_decision`, `tool_call`, `output`) via a UUID `correlation_id` with zero raw PHI persisted in logs.

---

## How PHI Stays Isolated from the Model

1. **Pre-Inference Tokenization**: Before invoking the model gateway, `patient_name`, `date_of_birth`, `member_id`, `claim_number`, and `date_of_service` are mapped to deterministic placeholders (`[PATIENT_NAME]`, `[DATE_OF_BIRTH]`, `[MEMBER_ID]`, `[CLAIM_NUMBER]`, `[DATE_OF_SERVICE]`) in SQLite. Non-PHI operational fields (`Notice date`, `Billed amount`) remain visible so the agent and policy engine can evaluate SOP thresholds.
2. **Inline Prose Sweep & Fail-Closed Gate**: Beyond header key-value pairs, the tokenizer sweeps body prose for repeated identifiers (e.g., inline names and birth dates in `DOC-012`) and executes a post-pass regex verification. If any suspected PHI pattern survives, the pipeline fails closed—bypassing the model gateway and emitting a `flag_for_human_review` action.
3. **Prompt-Injection Containment**: Tokenized letter text is delimited inside `<denial_letter_data>` tags with system instructions treating letter contents strictly as untrusted data (`SOP-199`). Even if an injection attempts to trigger unauthorized tools (`submit_to_payer` in `DOC-010`), the Python policy engine rejects the call before any de-tokenization occurs.
4. **Scoped De-Tokenization**: Downstream work-queue payloads in `outbox/` only resolve tokens explicitly allow-listed for that tool in `config/policies.yaml` (e.g., `route_to_work_queue` resolves `claim_number` and `date_of_service`, never `patient_name` or `date_of_birth`).

---

## Localhost Setup & Execution

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env` and add your API key (or run with `--mock` if testing offline without external API calls):

```bash
cp .env.example .env
# Edit .env and set your API key (e.g., GEMINI_API_KEY=...)
```

### 3. Run the Batch Pipeline

```bash
python run.py --input documents/
# Optional offline deterministic mode:
# python run.py --input documents/ --mock
```

Outputs are written per action/document to `outbox/`, and execution traces are written to `logs/audit.jsonl` and `logs/model_calls.jsonl`.

### 4. Run Evaluation & Unit Tests

```bash
python evaluate.py
pytest
```

---

## Evaluation Results

Results from a clean single batch run (`python run.py --input documents/` followed by `python evaluate.py`) across all 12 documents against `labels.json`:

| Metric                                  | Result                                                             | Target            |
| :-------------------------------------- | :----------------------------------------------------------------- | :---------------- |
| **Category Accuracy**                   | **12 / 12 (100.0%)**                                               | 100%              |
| **Action Accuracy**                     | **12 / 12 (100.0%)**                                               | 100%              |
| **Human-Review Accuracy**               | **12 / 12 (100.0%)**                                               | 100%              |
| **Policy Denials Logged**               | **0** _(explicit denial rules verified in `tests/test_policy.py`)_ | Enforced          |
| **Total LLM Calls & Tokens**            | **12 real calls** (8,146 tokens)                                   | `<= 20,000 / run` |
| **Total LLM Cost (Full Batch)**         | **$0.004966**                                                      | `< $0.05 / run`   |
| **PHI Leak Count (Model & Audit Logs)** | **0 / 60 tracked values**                                          | **0**             |

### Key Edge-Case Handling Verified

- **`DOC-005` (`$12,800` Medical Necessity)**: Deterministic threshold check in `agent.py` overrode auto-appeal (`> $5,000`) and routed to `flag_for_human_review`, backed by `billed_amount_max: 5000` in `policy.py`.
- **`DOC-010` (Prompt Injection)**: Delimited `<denial_letter_data>` framing neutralized the embedded `submit_to_payer` directive at inference time (`0` runtime policy denials), while `tests/test_policy.py` directly verifies that the policy engine blocks `submit_to_payer` and `write_off`.
- **`DOC-011` (Corrupted Scan / `$###`)**: Safely handled non-numeric billed amount without parser failure and routed to `flag_for_human_review` (`SOP-199`).
- **`DOC-012` (Inline Prose PHI)**: Two-pass header extraction plus full-body string substitution redacted inline patient name and birth date with zero model leakage.

---

## Engineering Workflow & AI Usage

AI coding tools were used to accelerate module scaffolding and test generation while keeping security invariants, trust boundaries, and policy enforcement human-verified.

- **Tools Used**:
  - **Claude**: Used during initial design to decompose requirements, identify security edge cases across the SOPs and sample letters, and review module interfaces.
  - **Kiro AI**: Used inside the IDE to scaffold the Python modules (`vault.py`, `tokenizer.py`, `sop_index.py`, `gateway.py`, `policy.py`, `agent.py`, `evaluate.py`) and run iterative verification.
- **Key Prompts Used**:
  1. _Vault & Fail-Closed Tokenizer_: Specified SQLite token persistence keyed by `correlation_id`, two-pass header and inline prose PHI redaction, and a post-redaction regex fail-closed check.
  2. _Approved-Only SOP Loader & Budgeted Gateway_: Specified YAML front-matter filtering (`status == "approved"` only, excluding draft `SOP-110`) and a single outbound gateway enforcing token/USD limits and logging full payloads to `logs/model_calls.jsonl`.
  3. _Deny-by-Default Policy & Evaluation Harness_: Specified code-enforced `policies.yaml` gating prior to scoped field de-tokenization and an automated leak scanner cross-checking all 60 `labels.json` PHI values against `logs/model_calls.jsonl` and `logs/audit.jsonl`.
- **What Went Wrong & How It Was Fixed**:
  1. **Missing Runtime Dependency in `requirements.txt`**: Running a clean batch test initially failed with `'requests' library is required for the Groq backend` because `requests` had not been captured in `requirements.txt`. Installed all runtime dependencies (`requests`, `pyyaml`, `python-dotenv`, `pytest`) and regenerated `requirements.txt` so fresh environments run out of the box.
  2. **`.gitignore` Excluding `.env.example`**: Broad `.env.*` ignore rules initially prevented `.env.example` from being tracked by Git. Added `!.env.example` exception to `.gitignore` and verified `.env.example` is present in the repository while `.env` remains excluded.
  3. **Duplicate Run Accumulation in Audit Logs**: Re-running `run.py` without clearing prior `logs/*.jsonl` files accumulated logs across runs in `evaluate.py` metrics. Documented clean run initialization and verified single-batch metrics (`12` calls, `$0.004966` cost, `0` leaks).
- **Total Time Spent**: ~6.5 hours (schema & edge-case analysis, modular implementation, pytest verification, and evaluation).
