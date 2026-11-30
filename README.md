# Harness² — cross-harness evaluation of GUI agents on OSWorld

<p align="center">
  <a href="https://arxiv.org/abs/2611.36377"><img src="https://img.shields.io/badge/arXiv-2611.36377-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://masslab-sii.github.io/Harness2/"><img src="https://img.shields.io/badge/Project-Page-1f6feb?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Results-Leaderboard-f0a04b?logo=googlesheets&logoColor=white" alt="Results"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-6f42c1?logo=bookstack&logoColor=white" alt="Citation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3fb4c9" alt="License: Apache-2.0"></a>
  <a href="https://github.com/MassLab-SII/Harness2/actions/workflows/tests.yml"><img src="https://github.com/MassLab-SII/Harness2/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
</p>

Harness² is, to the best of our knowledge, **the first configurable, composable framework for cross-harness evaluation
of desktop GUI agents**, introduced in the paper [**"Harness Tax for GUI Agents"**](https://arxiv.org/abs/2611.36377).
It runs the same model on the same OSWorld tasks under **126 harness configurations**,
so you can measure how much a GUI agent's score depends on the harness rather than on the model.

<p align="center">
  <img src="docs/assets/harness_tax.png" width="100%" alt="Harness Tax: Qwen3.8 Flash Next falls from 81.64 to 28.90 when only the action interface changes">
</p>

> **The Harness Tax.** Same model (Qwen3.8 Flash Next), same 55 tasks; only the action interface switches from one
> to another, and the mean task score falls from 81.64 to 28.90.
> On one task (b), the reference harness solves it, while the alternative ends after three rejected attempts before any action runs.

```
3 output protocols × 3 action interfaces × 7 history/image pairs × 2 resolutions = 126 configurations
```

The paper evaluates eight models on 55 fixed OSWorld tasks (6,930 episodes per model).
This repository ships the exact task suite, prompts, parsers, tool schemas, executors and
the record/report pipeline used for those runs. The [project page](https://masslab-sii.github.io/Harness2/) has the leaderboard and
an interactive browser of all 126 configurations.

## Results

<p align="center">
  <img src="docs/assets/component_scores.png" width="100%" alt="Harness choices produce model-specific score gaps">
</p>

> **Harness choices produce model-specific score gaps.** For each component, the blue bar is the lowest setting mean
> and the red hatched extension is the gap to the highest one; open markers identify the settings.
> The action interface moves Qwen3.8 Flash Next and Kimi K3 in opposite directions.

| Model | HI | Mean | Worst | Best |
|---|---:|---:|---:|---:|
| GPT 6 Astra | **73.62** | **88.31** | 57.99 | 94.37 |
| Claude Fable 5 | 57.28 | 75.58 | 14.29 | 94.07 |
| Qwen3.8 Flash Next | 52.39 | 72.89 | 9.09 | 92.36 |
| GLM 5.3 Flash | 46.60 | 67.99 | 10.91 | 90.71 |
| DeepSeek v4.1 Flash | 43.73 | 62.87 | 24.35 | 88.91 |
| Kimi K3 | 38.17 | 58.27 | 3.77 | **95.87** |
| Qwen3.5 397B | 14.48 | 24.62 | 1.82 | 81.62 |
| Kimi K2.6 | 12.31 | 20.45 | 0.00 | 56.00 |

Sorted by HI (Harness Index), which summarizes mean performance and cross-harness variability; see the [paper](https://arxiv.org/abs/2611.36377).
Worst and Best are over the 126 per-configuration means.
A high best-case score does not imply robustness: Kimi K3 has the highest single configuration (95.87) but an HI of 38.17.

## Configuration space

| Component | Values |
|---|---|
| Output protocol | `native_tool_calls` (API `tools`), `python_block`, `json_block` |
| Action interface | `unified_schema`: one action-discriminated `computer_use` tool, 0–999 coordinates |
| | `code_as_action`: PyAutoGUI programs, image-pixel coordinates |
| | `primitive`: typed functions, image-pixel coordinates |
| History / screenshots | `full` × {1, 5, 10}, `recent_k` × {1, 5, 10} (K = number of screenshots), `step_brief` × 1 (operation briefs) |
| Input resolution | `1920x1080`, `1280x720` |

A configuration ID concatenates the five values, for example
`native_tool_calls__unified_schema__images1__full__1920x1080`.
The reference configuration (`HarnessConfig()` default) is
`native_tool_calls__unified_schema__images5__full__1920x1080`.

Shared across all configurations: a budget of 50 decisions per episode (a decision is one model
response and may contain several calls), at most three format attempts per decision with no error
feedback, and scoring by the original OSWorld task grader. See [docs/protocol.md](docs/protocol.md).

## Installation

Python ≥ 3.10. `prompt`, `decode`, `matrix`, `validate` and `report` use only the standard library;
running episodes needs Pillow, and the remote backend also needs `requests`.

```bash
git clone https://github.com/MassLab-SII/Harness2.git && cd Harness2
pip install -e ".[run]"     # or ".[run,remote]"; plain "pip install -e ." for offline use
python -m harness2 validate # checks the source manifest and the bundled 55-task suite
```

To execute episodes locally you also need an [OSWorld](https://github.com/xlang-ai/OSWorld)
checkout with a working `DesktopEnv` provider (VMware, VirtualBox, Docker, ...). Follow the OSWorld
setup guide first and make sure its own quick-start runs.

## Quick look (no VM, no model calls)

```bash
# Render the system prompt of one configuration
python -m harness2 prompt --format json_block --tools primitive --resolution 1280x720

# Decode a model response and show the compiled executor plan
python -m harness2 decode --format python_block --tools code_as_action --response my_reply.txt

# Freeze an execution plan: 126 configurations × 55 tasks
python -m harness2 matrix --output plans/main126
```

## Running an evaluation

1. **Model endpoint.** Any OpenAI-compatible Chat Completions endpoint.
   `--base-url` **must include `/v1`** (the client appends `/chat/completions`).
   The API key is read from the environment variable named by `--key-env` (default `BENCHMARK_API_KEY`).
   Request parameters go in a JSON file (`--parameters`), see `examples/provider_parameters.json`.
2. **Completion judge.** A model that is called only when a response is pure prose and fails the parser,
   to decide whether it explicitly declares the task finished. Configure it with a JSON file
   (`examples/completion_judge.json`). Its `base_url` must **not** include `/v1`
   (the client appends `/v1/chat/completions`). The token lives in a separate file with mode `600`;
   it is read per request and never written to any record.
3. **Environment.** `examples/env_local.json` passes its fields to OSWorld's `DesktopEnv`
   and needs `--osworld-root`. The desktop always runs at 1920×1080; the 1280×720 configurations
   downscale the screenshots shown to the model and map coordinates back. `examples/env_remote.json` targets a desktop-pool manager service
   (optional; see `harness2/backend.py` for the HTTP contract).

Run a single episode:

```bash
export BENCHMARK_API_KEY=...   # never commit this
python -m harness2 run \
  --plan plans/main126/plan.json \
  --harness-id native_tool_calls__unified_schema__images5__full__1920x1080 \
  --task-id <task-id> \
  --model <model-name> --base-url https://api.example.com/v1 \
  --parameters examples/provider_parameters.json \
  --env-config examples/env_local.json --osworld-root /path/to/OSWorld \
  --completion-judge-config examples/completion_judge.json \
  --reasoning-replay provider_fields --request-timeout 600 \
  --output runs/demo/episode
```

`--reasoning-replay provider_fields` sends provider reasoning fields back in later turns;
use `omit` for services that do not accept them (we used `omit` for GPT and Claude).

Run a whole matrix with bounded concurrency (preview by default; add `--execute` to start):

```bash
python tools/run_matrix.py --plan plans/main126/plan.json \
  --model <model-name> --base-url https://api.example.com/v1 \
  --parameters examples/provider_parameters.json \
  --env-config examples/env_local.json --osworld-root /path/to/OSWorld \
  --completion-judge-config examples/completion_judge.json \
  --reasoning-replay provider_fields --request-timeout 600 \
  --concurrency 8 --output runs/my-model            # --execute
```

Use `--harness-id` / `--task-id` (repeatable) to run a subset. The runner never overwrites an
existing episode directory, and stops dispatching when an unscored result needs review.

Aggregate finished episodes:

```bash
python -m harness2 report --results runs/my-model
```

The report lists per-configuration summaries, paired comparisons against the reference configuration,
and, once a model's harness × task matrix is complete, the paper's metrics (HI, Mean, Worst, Best, SD, P10, P90).

## Task suite

`suites/osworld55/` contains the 55 OSWorld task definitions used in the paper (unchanged files,
with SHA-256 hashes in `suite.json`): Chrome 3, GIMP 6, Calc 6, Impress 6, Writer 6,
multi-application 5, OS 6, Thunderbird 6, VLC 5, VS Code 6. Five further tasks of the original
60-task selection depend on live web content and are listed under `excluded` in `suite.json`.
`tools/select_tasks.py` documents the score-blind selection procedure.

## Repository layout

```
harness2/        framework package (config, prompts, parsers, tools, runner, backends, report, metrics)
suites/osworld55 the evaluation task suite
tools/           run_matrix.py (campaign runner), freeze_sources.py, select_tasks.py
tests/           offline unit tests (no VM, no network)
docs/            protocol.md (overview), implementation_notes.md (detailed rules)
examples/        configuration templates without credentials
```

Run the tests (`pip install -e ".[test]"` first):

```bash
PYTHONPATH=$PWD:$PWD/tests python -m unittest discover -s tests
```

`SOURCE_MANIFEST.json` pins the hash of every source file; `validate`, `matrix` and `run` refuse to
start if the code differs. After editing code, run `python tools/freeze_sources.py` and
create a new plan. Results from different source versions should be reported separately.

## Safety note

Code-as-action executes model-written Python on the evaluation desktop. Run it only inside
disposable OSWorld VMs or containers; the prompt-level restrictions are not a security sandbox.

## Citation

```bibtex
@article{zhao2026harnesstax,
  title   = {Harness Tax for GUI Agents},
  author  = {Ji Zhao and Taiqiang Wu and Xinlei Yu and Caoyuan Ma and Haiyuan Wan and Wenzheng Chang and
             Hongyang Li and Shuai Dong and Wenpu Liu and Jinghao Zhang and Zheming Liang and Yuqi Xu and
             Ziyue Wang and Haowen Hou and Dianyi Wang and Jun Yu and Yufei Gu and Zeke Xie and
             Ngai Wong and Xuehui Wang and Yongfu Zhu and Jiaqi Wang and Wenqi Shao},
  journal = {arXiv preprint arXiv:2611.36377},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.36377}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Task definitions come from
[OSWorld](https://github.com/xlang-ai/osworld) (Apache-2.0).
