# GRAFT: retrieval-guided robot embodiment planning

Simulation-only research code and compact experiment results for **Physical AI Shapes Robots with Experience Dictionary**. GRAFT uses offline, simulator-confirmed embodiment examples to guide a language model on new manipulation tasks without simulator feedback during inference.

Hardware experiments, controllers and hardware-specific prompts are outside this release.

## Repository layout

```text
GRAFT_public/
  graft/
    planning/       # LLM planner, configuration parser and experiment runner
    simulation/     # MuJoCo model and sampled feasibility evaluation
    prompts/        # Offline and mode-specific prompts, loader and selector
    paths.py        # Shared repository-relative paths
  analysis/         # Experience-generation and zero-shot plotting code
  scripts/          # Experiment, plotting and dictionary-upload entry points
  data/
    tasks/          # Four original task CSVs
    experience/
      prehensile/   # 30 confirmed-success retrieval records
      nonprehensile/ # 32 confirmed-success retrieval records
  assets/meshes/    # Motor-seat mesh required by MuJoCo
  results/          # Compact tables, saved prompts and metadata for 24 runs
```

The scientific code is organized as the `graft` package. Bulk proposal JSONs,
generated XMLs, full conversations, videos and unused experiments are omitted.
Historical source filenames inside experience records refer to the original logs;
those bulk logs are not included.

## Setup

Use Python 3.11 or 3.12 in a virtual environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements describe compatible public-code dependencies, not the historical environment used to generate the saved results. MuJoCo rendering may require platform-specific graphics setup. Statistical analysis of the included results does not use MuJoCo or the OpenAI API.

`requirements-tested.txt` pins the direct dependency versions used for this release's Python 3.12 / Windows checks. The release was checked by regenerating the aggregate plots, loading both manipulation-mode models and stepping their controllers, and verifying the upload SDK methods without API calls. New full-budget planning runs and live dictionary uploads were not executed during packaging.

## Plot the reported results

Run the commands below from this repository's root:

```bash
python -m scripts.plot_results
```

`scripts/plot_results.py` writes plots to `figures/` and prints aggregate statistics. It makes no API calls and runs no simulations.

| Condition | Prehensile confirmed feasibility | Nonprehensile confirmed feasibility |
| --- | ---: | ---: |
| Earlier-prompt baseline | 0.0% | 20.0% |
| Matched instruction-only control | 0.0% | 36.7% |
| GRAFT | 81.7% | 61.7% |

Each condition uses the same 20 held-out tasks per mode across three language-model repetitions. Offline generation uses the same 40 tasks per mode across three repetitions; final confirmed feasibility averages 76.7% and 74.2%, respectively. The historical `pearl` directory names are retained for traceability and correspond to GRAFT.

## Run new experiments

Set `OPENAI_API_KEY` in your shell. New planning runs use the OpenAI API and incur API and, for retrieval, storage charges. Do not commit credentials.

```bash
# Linux/macOS
export OPENAI_API_KEY=YOUR_API_KEY
# PowerShell equivalent: $env:OPENAI_API_KEY = 'YOUR_API_KEY'
```

The launcher chooses the original prompt, task CSV and iteration budget explicitly:

```bash
# Offline experience generation: shared prompt, 40 tasks, up to 10 proposals/task.
python -m scripts.run_experiment experience --mode prehensile --run-id preh_experience_new

# Held-out earlier-prompt baseline: 20 tasks, one proposal/task, no retrieval.
python -m scripts.run_experiment baseline --mode prehensile --run-id preh_baseline_new

# Matched inference prompt without retrieval: 20 tasks, one proposal/task.
python -m scripts.run_experiment instructions --mode prehensile --run-id preh_instructions_new
```

For nonprehensile experiments, replace `--mode prehensile` with `--mode nonprehensile` and choose a distinct run ID. `--num-tasks 1` can be used for a small functional run. Add `--dry-run` to inspect a command without making API calls or running simulation. Add `--resume` with the same explicit run ID and settings to resume an interrupted run.

The task CSVs in `data/tasks/` contain 120 experience-generation rows and 60 evaluation rows per mode. The reported cohorts use **zero-based rows 0-39** and **0-19**, respectively. The launcher selects those cohorts by default; the original CSVs are preserved in full.

### Retrieval-enabled GRAFT

Upload the supplied records from `data/experience/` for the relevant mode to your own OpenAI account:

```bash
python -m scripts.upload_dictionary --mode prehensile
python -m scripts.run_experiment graft --mode prehensile --run-id preh_graft_new --vector-store-id YOUR_VECTOR_STORE_ID
```

Upload nonprehensile records separately with `--mode nonprehensile`. Each mode uses its own store. The upload helper waits for indexing and prints the new store ID. `--dry-run` checks the local record count without accessing the API. You can alternatively set `GRAFT_VECTOR_STORE_ID` in your shell.

Private original vector-store IDs are not distributed. The provided records reproduce the local dictionary contents; fresh model outputs and managed file-search behavior need not match historical outputs exactly. The helper uploads existing records; generation/curation of a new dictionary is not automated by this release.

## Evaluation protocol

- A proposal is assessed using start-position coverage, target-position coverage, graph connectivity, monitored unintended contacts and actuator-tracking stability under attached payloads.
- An initially feasible proposal is evaluated with two additional fixed seeds; confirmation requires the initial evaluation and at least one confirmation evaluation to pass.
- Offline episodes terminate after confirmation. Plotting carries the successful terminal state forward; these are not additional model calls or simulations.
- Held-out evaluation generates one proposal without simulator feedback; simulation then assesses that frozen proposal.
- These checks evaluate sampled embodiment feasibility, not complete object-manipulation trajectories.

Copyright notices in source files are retained. A project-wide license has not been assigned in this export.

New experiment outputs are written to `results/<run-id>/`. Standalone planner logs and commands use `outputs/`; aggregate figures use `figures/`. Existing saved run folders are protected against accidental reuse unless `--resume` is explicitly supplied.
