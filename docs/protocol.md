# Evaluation protocol

This page summarizes what Harness² holds fixed and what it varies. Detailed parsing, execution
and record rules are in [implementation_notes.md](implementation_notes.md).

## What varies: five harness components

**Output protocol** — how the model expresses its actions.

- `native_tool_calls`: tools are registered through the API `tools` field (`tool_choice=auto`,
  `parallel_tool_calls=true`); the model returns API tool calls.
- `python_block`: the model writes tool calls as Python function calls in a fenced block.
- `json_block`: the model writes JSON call objects (`{"action_type": ..., "parameters": {...}}`)
  or arrays of them in fenced json blocks.

**Action interface** — the action space exposed to the model.

- Primitive API (`primitive`): separate typed functions (`click`, `type_text`, `hotkey`,
  `scroll`, `drag`, ..., `finish`) with absolute image-pixel coordinates.
- Unified-schema API (`unified_schema`): one `computer_use` tool whose `action` field selects the
  operation; coordinates on a normalized 0–999 grid.
- Code-as-action (`code_as_action`): `execute_pyautogui_code` runs a PyAutoGUI program
  (loops allowed) with image-pixel coordinates, plus `computer`, `take_screenshot`,
  `wait_for_state` and `finish_task`.

Under every protocol, one response may contain several calls; they execute in order and count as
one decision.

**Screenshot budget** — 1, 5 or 10 most recent screenshots are sent as images; older
screenshots are replaced by a fixed placeholder text in their chronological position.

**Textual history**

- `full`: every earlier decision is kept as the model's original assistant message.
- `recent_k`: the last K decisions (K = screenshot budget) are kept verbatim; earlier ones are
  listed as one-line "Previous operations" built from the model's own `Action:` descriptions.
- `step_brief` (operation briefs): every earlier decision appears only as such a one-line
  description; paired only with one screenshot.

**Input resolution** — the desktop always runs at 1920×1080. At `1280x720`, screenshots are
downscaled for the model and model coordinates are mapped back to desktop pixels by the executor.

The seven history/screenshot pairs × 3 × 3 × 2 give the 126 configurations (`matrix main126`).

## What is fixed

- Task suite: 55 OSWorld tasks (`suites/osworld55`), each scored by its original OSWorld grader.
- Same system-prompt skeleton, task text and inference parameters for every configuration of a model.
- Budget: 50 decisions per episode.
- Format retries: at most three attempts per decision. A failed attempt executes nothing and the
  retry uses exactly the same input (no error message is shown). After three failures the episode
  scores 0 without calling the grader.
- Completion: a model ends the episode with the interface's finish action or by an explicit
  call-free completion statement ("Task completed."). Statements that the deterministic rules
  do not recognize are sent to the completion judge, which only decides whether the message
  declares completion; the OSWorld grader still decides the score.
- Unscored outcomes: provider, environment and grader failures are recorded as unscored and are
  never converted to zero.

## Records

Each episode directory contains the plan/configuration identity, the raw request and response of
every attempt, the parsed calls, execution receipts, screenshots, the grader result and full
provenance (source manifest hash, task hash, provider parameters, endpoint hash, judge identity).
No credential is written.

## Scope of this release

The validation-feedback study in the paper (returning parser errors to the model) and the SFT
experiment are not part of this release; all 126 configurations run without feedback, as in the
main study.
