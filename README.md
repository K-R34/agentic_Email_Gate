# Email Action Agent

A Python CLI package that parses the supplied email fixtures, sends the exact user text and conversation history to the mock API, validates its proposed function calls, executes approved case-fee changes, and reports confirmed results.

The mock API is deliberately limited to the exact example requests. It is not a general-purpose language model. The program does not connect to a real mailbox, send email, or provision AWS infrastructure.

## Project structure

- `src/email_action_agent/domain/`: typed models, the declarative tool registry (`tools.py`) and the deterministic policy that validates model-proposed calls (`policy.py`).
- `src/email_action_agent/application/`: the agent loop (`agent.py`), the tool gateway (`gateway.py`), the ports the agent depends on (`ports.py`) and replies based on execution results.
- `src/email_action_agent/infrastructure/`: email parsing, mock API access, tool execution, optional local state, and run tracing (`trace.py`).
- `src/email_action_agent/cli.py`: command-line setup and entry point.
- `pyproject.toml`: packaging metadata for the `src` layout. `requirements.txt` installs the package in editable mode (`-e .`) together with Flask, which the mock server and tests need.
- `tests/email_action_agent/`: unit tests mirroring the package layers, the CLI, and cross-layer integration tests; `emails/` contains the supplied fixtures.

## Agentic design

The guide in `docs/agentic-ai-guide.pdf` separates what an agent may *decide* from what it may *do*. This project follows that split: the model interprets the email and proposes actions; deterministic code decides whether each proposal is allowed.

**Agent type:** a single-agent, goal-based agent with memory (conversation history and a confirmed-action ledger). It does not learn. One conductor suits this sequential, auditable workflow; a multi-agent mesh would add coordination cost without a benefit here.

| Guide concept | Where it lives |
|---|---|
| Perception | `infrastructure/email_parser.py` extracts the newest message; quoted text is kept separately as untrusted history. |
| Reasoning and planning | The model (the mock) interprets the wording and proposes function calls. `policy.extract_requests` does not interpret; it only lists the case and percentage the email states, so a proposal can be checked against it. |
| Action and tool calling | `domain/tools.py` declares each tool (schema, bounds, `mutating`, risk, idempotency). Every call gets a `call_id` that links it to its result. |
| ReAct loop | `EmailActionAgent` runs a bounded think-act-observe loop (`--max-steps`, default 3): validate, authorize, execute, send results back, and let the model request more. |
| Agent gateway | `application/gateway.py` is the only route to tools: sender allowlist, tool permissions, per-message call budget, approval rules, kill switch and dry run. |
| Human in the loop | Ambiguous or unstated requests return `needs_clarification`. Discounts deeper than `--approval-threshold` return `needs_approval` with an approval key bound to that message, tool and exact parameters. |
| Memory | Short-term: conversation history. Long-term: the optional SQLite ledger (`--state-file`). |
| AgentOps | `--trace-file` writes a JSON-lines trace and metrics (see below). |
| Orchestration and ports | `application/ports.py` defines `LlmClient`, `ToolGatewayPort`, `MemoryStore`, `TraceSink` and `Notifier`. |

How a proposal is validated (all-or-nothing for each batch; one bad call rejects the whole batch):

1. Every call must match a registered tool and its parameter schema, with no extra fields.
2. A discount must match a (case, percentage) pair the newest email states. A call for any other case or percentage is rejected as a hallucination.
3. A reversal (multiplier above 1) is allowed only in a correction and only if it exactly inverts a confirmed earlier discount from this thread and sender. The reversal and the new discount must come together, in that order.
4. A case already attempted for this email is never changed again, whatever the outcome.

The independent instructions in one email may be requested over several steps; any instruction the model never requests is reported as not done rather than claimed.

Limits of this design: the supplied mock only understands the three fixture prompts, so free-form wording is covered by tests with a scripted model rather than by the mock. The email parser and the default wiring in `EmailActionAgent` are still concrete classes; the ports cover the model, gateway, memory, tracing and notification.

## Production architecture proposal

Task Objective 2 is documented in [docs/aws-architecture.md](docs/aws-architecture.md). It contains a proposed AWS deployment diagram, detailed processing flow, security, operations, DevOps notes, and trade-offs. It is documentation only.

## Requirements

- Python 3.10 or later
- The supplied `requirements.txt` (also installs the `email_action_agent` package from `src/` in editable mode, so changes take effect without reinstalling)

## Setup

Run these commands from the project root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is blocked by PowerShell's execution policy, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal,
then run the activation command again. This change lasts only for that process.
On systems with the Python launcher installed, `py -m venv .venv` is an alternative.

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Start the mock server

Keep the server running in one terminal:

```text
python server.py
```

It listens at `http://localhost:5000`.

## Mock API reference

The supplied `server.py` accepts JSON requests at these endpoints:

### `POST /chat`

Send a prompt and conversation turns to request function calls:

```json
{
  "content": [{"role": "user", "text": "discount case 123 by 20%"}],
  "prompt": "discount case 123 by 20%"
}
```

An example successful response is:

```json
{
  "function_calls": [
    {"function": "change_case_fees", "params": {"id": 123, "percentage": 0.8}}
  ],
  "response": ""
}
```

After executing the calls, send `content` and a non-empty `function_results`
array to the same endpoint to request a final response. Each result contains
the case data below or an `error` field. The response has the same
`function_calls` and `response` fields. The mock recognizes only its exact
example prompts and can randomly return an empty response or a hallucinated call.

### `POST /function/change_case_fees`

Example request:

```json
{"id": 123, "percentage": 0.8}
```

Example successful response:

```json
{"id": 123, "name": "Project Important", "fees": 80000}
```

`percentage` is a **multiplier**, not a percentage-point value: `0.8`
applies a 20% discount. The endpoint mutates the in-memory case fees and
may return an error, including a simulated `504`. Restarting the server
resets the case data. Calls should be validated before execution; do not
replay an uncertain mutation without checking its outcome.

## Run the email scenarios

In a second terminal, with the virtual environment active and from the project root, run all three files **in conversation order in one process**:

```text
python -m email_action_agent --email emails/1.txt emails/2.txt emails/3.txt
```

The same mock-server process must remain running for the whole command because its case data is in memory. The CLI will:

1. Process `emails/1.txt` as the user's initial request.
2. Record `emails/2.txt` as the agent's reply; it does not trigger a function call.
3. Process `emails/3.txt` as the correction, with the exact original user text retained in conversation history.

Expected successful state changes:

| After processing | Case 123 | Case 456 |
|---|---:|---:|
| Initial request | £80,000 | £10,000 |
| Correction | £100,000 | £8,000 |

The CLI prints a JSON outcome for each file, including its role, status, response, model response, and tool-call results. It returns a nonzero exit code when a request fails, is rejected, or cannot be processed.

Alternatively, on Windows, the included PowerShell script creates the virtual environment if needed, installs dependencies, starts the mock server, runs all three examples, and stops the server:

```powershell
.\run-project.ps1
```

If PowerShell says the script is blocked by the current execution policy, run it with a one-process policy override (this does not change the machine-wide policy):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run-project.ps1
```

The one-command script starts the mock with a fixed random seed so this walkthrough is repeatable and avoids intermittent mock hallucinations. To exercise the mock's random failure and hallucination paths, run `python server.py` manually instead; the automated tests also cover those paths deterministically.

To process only the first email:

```text
python -m email_action_agent --email emails/1.txt
```

### Process the correction in a separate run

The third email contains the previous conversation, but its quoted text is not proof that the earlier action actually happened. To record confirmed actions across CLI runs, start the **local** mock with the session-aware launcher:

```text
python run_mock_server.py
```

In another terminal, with the virtual environment active, process the initial request and then the correction:

```text
python -m email_action_agent --state-file agent-state.sqlite --email emails/1.txt
python -m email_action_agent --state-file agent-state.sqlite --email emails/3.txt
```

Keep the same mock server running for both commands. The agent reconstructs the quoted thread from the third email, and checks its previous message reference, sender, and confirmed action in the state file before reversing the discount.

The state file is a local SQLite execution record, not a production audit system. The session-aware launcher exposes an unauthenticated, local-only endpoint with a startup identifier and case fees; use it only on a trusted machine, without other clients changing the same cases concurrently. The file is matched to the specific running mock instance and its case fees. A server restart resets the mock's data: start again with a **new state file** and process email 1 before email 3. If an operation is interrupted or fails after execution starts, the state stays pending and further use is refused; restart the mock and use a new state file instead of replaying an uncertain mutation. A correction without a confirmed record is safely rejected. The original `python server.py` does not expose the session endpoint and therefore cannot be used with `--state-file`.

Optional client settings:

```text
python -m email_action_agent --base-url http://localhost:5000 --timeout 5 --max-chat-attempts 3 --email emails/1.txt
```

## Any-language emails (Amazon Bedrock)

The mock server only understands the exact English fixtures. For emails in any language, run the agent with a real multilingual model:

```text
pip install -e ".[bedrock]"
python -m email_action_agent --llm bedrock --bedrock-model-id <model-or-inference-profile-id> --aws-region <region> --email emails/1.txt
```

AWS credentials come from the standard environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, a profile or a role); the model id and region can also be set with `BEDROCK_MODEL_ID` and `AWS_REGION`. The model must support the Converse API with tool use. The mock server must still be running, because it provides the case-fee API.

`infrastructure/bedrock_client.py` (`BedrockClient`) fills three ports:

- **Interpreter** reads the email in any language and reports its language, whether it is a correction, and the (case, percentage) pairs it states.
- **LlmClient** proposes the `change_case_fees` calls through function calling, exactly as the mock did.
- **Translator** writes the reply in the sender's language. The reply is still composed from confirmed tool results in English first. If the translation changes any figure, or translation fails, the English reply is returned. `reply_english` and `language` are added to the CLI output when a translation was used.

Safety does not rely on understanding the language. `domain/policy.ground_interpretation` requires every case number and percentage the model reports to appear as digits in the email (any script: Latin, Arabic-Indic, fullwidth and so on), so a model cannot invent them. Numbers written as words are not trusted: that instruction is dropped, and the sender is asked to restate it with digits. Proposed calls are then validated against those grounded requests, with the same approval, allowlist, budget and kill-switch rules as before. If the model is unavailable, nothing runs (`unsupported_request`).

Translated replies end with the language-neutral tag `[email-action-agent reply]`. When one is quoted back in a later email, `infer_role` recognises it as the agent's own words in any language (English replies are still recognised by their wording). Quoted text stays untrusted history either way.

## Operating the agent

Optional flags (all default to the behaviour described above):

| Flag | Effect |
|---|---|
| `--llm {mock,bedrock}` | Model that reads the emails (default `mock`). See "Any-language emails". |
| `--bedrock-model-id ID`, `--aws-region REGION` | Bedrock settings, used with `--llm bedrock`. |
| `--max-steps N` | Maximum think-act-observe steps per email (default 3). Later steps may only request cases not yet attempted. |
| `--allowed-sender ADDRESS` | Only act for this sender (repeatable). Compared by address, not display name. Default: any sender. |
| `--approval-threshold PERCENT` | Discounts deeper than this need approval (default 50). |
| `--approve KEY` | Approve a pending operation using the key printed in its `needs_approval` outcome. The key is bound to the message, tool and exact parameters. |
| `--dry-run` | Validate and authorize the model's calls but execute nothing (`dry_run` status). |
| `--kill-switch-file PATH` | Refuse all actions while this file exists; it is checked before every step. |
| `--trace-file PATH` | Append a JSON-lines trace. |

Outcome statuses beyond `succeeded`: `partial_success`, `unknown`, `failed`, `rejected` (policy), `denied` (gateway), `needs_clarification`, `needs_approval`, `dry_run`, `unsupported_request` and `context_recorded`. Only `succeeded` and `context_recorded` give a zero exit code.

### Trace and metrics

`--trace-file` records, per run (`run_id` is also in the CLI output): the model's responses (call count, empty, attempts, latency), each policy decision and its reason, each gateway decision, each tool call (`call_id`, parameters, outcome, attempts, latency, unknown outcome) and the final status. A closing `metrics_summary` event reports counters such as `policy_rejected`, `model_empty_responses`, `model_retries`, `tool_retries`, `tool_outcome_unknown`, `policy_rejection_rate` and `tool_call_success_rate`. Email text and sender addresses are never written to the trace.

## Safety and failure behavior

- Only tools in the registry (`change_case_fees`) can be called. Calls must pass the schema and bounds, and be grounded in what the newest email states (see "Agentic design").
- Correction calls are validated as one batch against a confirmed earlier operation. The reversal and new discount execute in order.
- Multiple explicit instructions such as `discount case 123 by 20% and discount case 456 by 10%` can be validated and executed concurrently when a model returns matching calls for distinct cases. The supplied mock only recognizes its original exact examples, so this path is exercised with a deterministic test client, not the mock. Results preserve the model's call order.
- A correction whose thread has multiple eligible prior discounts is ambiguous: nothing runs and the reply asks which discount to undo (`needs_clarification`).
- A correction with no confirmed earlier discount is rejected; quoted text in the email is a claim, not proof.
- The mock has configured 10% random checks for empty chat responses, a conditional correction hallucination, and endpoint `504`s. These are probabilities for individual checks, not an overall run failure rate.
- The `1.5` reversal hallucination is reachable only when the exact original user turn `discount case 123 by 20%` is present in `content`. The program preserves and tests that text.
- Empty chat responses are retried up to the configured attempt limit. The mock's `504` is emitted before mutation, so that status can be retried a bounded number of times. Ambiguous transport failures and other server errors are not retried for mutations and are reported as unknown.
- A hallucinated or otherwise invalid call is rejected without executing any part of its batch.
- If the correction reversal succeeds but the new discount fails, the response explicitly reports partial success rather than claiming the correction completed.
- If a mutation's response is lost or invalid, its outcome is reported as unknown rather than claiming that nothing happened. Do not retry until the case state has been checked.
- The executor's final result ledger is authoritative. Model-generated response text is retained for inspection but is not used to claim an unconfirmed change.
- If the mock's final wording request returns its random `I couldn't process that request.` message, that wording request is retried up to three attempts. This never repeats a fee change; if every attempt fails, the reply still comes from the confirmed tool results.

## Tests

Run the unit and mock integration tests from the project root:

```text
python -m unittest discover -s tests -t . -v
```

`tests/` mirrors the package layout (`tests/email_action_agent/domain`, `application`, `infrastructure`, plus `integration` for cross-layer tests). The `-t .` option is required: it makes the project root the top-level directory so that `tests/email_action_agent` is not mistaken for the real `email_action_agent` package.

The tests use deterministic failure injection for retry, hallucination, and partial-success paths. They exercise the supplied Flask mock in-process and do not require a separate running server. They follow the guide's three tiers:

- **Component tests:** tool registry, policy, gateway, executor, tracing.
- **Trajectory tests** (`application/test_agent_loop.py`, `test_trace.py`): assert the exact sequence of model requests, validated calls and tool calls for scripted models, including step limits, repeated calls, free-form wording and prompt-injection text in quoted history.
- **End-to-end / failure matrix** (`integration/test_failure_matrix.py`): runs the three fixture emails against the real mock under 40 seeded random failure patterns and asserts that no hallucinated call reaches the server and that server state always equals the reported successful results.
