# endpoints-submission-cli

Command-line tool for managing MLPerf Endpoints benchmark runs and rolling
submissions against the PRISM Submission API.

---

## Table of contents

1. [Installation](#installation)
2. [Configuration](#configuration)
3. [End-to-end workflow](#end-to-end-workflow)
4. [Run commands](#run-commands)
   - [runs list](#runs-list)
   - [runs create](#runs-create)
   - [runs get](#runs-get)
   - [runs delete](#runs-delete)
   - [runs pin / runs unpin](#runs-pin--runs-unpin)
5. [Submission commands](#submission-commands)
   - [Submission statuses](#submission-statuses)
   - [submissions list](#submissions-list)
   - [submissions create](#submissions-create)
   - [submissions get](#submissions-get)
   - [submissions update](#submissions-update)
   - [submissions withdraw](#submissions-withdraw)
   - [submissions remove-run](#submissions-remove-run)
6. [Environment variable reference](#environment-variable-reference)
7. [Exit codes](#exit-codes)
8. [Run folder layout](#run-folder-layout)
9. [Development](#development)

---

## Installation

**Requires Python 3.10+.**

Install into a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install endpoints-submission-cli
```

Verify the installation:

```bash
endpoints-submission-cli --help
```

---

## Configuration

Commands that call the API need an API token. `check-submission`, `install-skill` and
`runs create --dry-run` do not. You can supply it in two ways (the flag takes
precedence):

| Method | Example |
|--------|---------|
| Environment variable | `export PRISM_USER_API_TOKEN=mlc_your_token_here` |
| Per-command flag | `--token mlc_your_token_here` |

One more environment variable sets where the CLI talks to:

| Variable | Default | Purpose |
|----------|---------|---------|
| `MLPERF_API_BASE_URL` | `https://endpointsapi.mlcommons.org` | Base URL of the PRISM Submission API. Override only for testing, e.g. `http://localhost:8080`. |

Add these to your shell profile for persistent configuration:

```bash
export PRISM_USER_API_TOKEN=mlc_your_token_here
# Only to test against a local API; the default is https://endpointsapi.mlcommons.org
# export MLPERF_API_BASE_URL=http://localhost:8080
```

---

## End-to-end workflow

### Register a run and create a submission

```bash
# 1. Register a benchmark run from a local result folder
endpoints-submission-cli runs create --path /results/my_run_2025_04

# Output:  Run created: d5d9873e-5eca-4f8d-a487-4be1cb8b440c
RUN_ID=d5d9873e-5eca-4f8d-a487-4be1cb8b440c

# 2. (Optional) Pin the run to prevent automatic expiry
endpoints-submission-cli runs pin --run-id $RUN_ID

# 3. Create a submission from one or more runs
endpoints-submission-cli submissions create \
  --division standardized \
  --scenario cop \
  --availability available \
  --run-ids $RUN_ID

# Output:
#   Submission created: a1b2c3d4-e5f6-7890-abcd-ef1234567890
SUB_ID=a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

### Withdraw a submission

```bash
endpoints-submission-cli submissions withdraw --submission-id $SUB_ID
# Sets the status to WITHDRAWN; the stored bundle is kept
```

---

## Run commands

### runs list

List all runs registered under your account.

```bash
endpoints-submission-cli runs list [--token TOKEN] [-j]
```

| Flag | Description |
|------|-------------|
| `--token TOKEN` | API token (falls back to `PRISM_USER_API_TOKEN`) |
| `-j` / `--json` | Print raw JSON instead of the rich table |

**Example:**

```bash
endpoints-submission-cli runs list
endpoints-submission-cli runs list -j | jq '.[].id'
```

---

### runs create

Parse a local run folder, register a run record with the API, and upload the
folder as a compressed archive.

```bash
endpoints-submission-cli runs create --path PATH [--token TOKEN] [--expires-at DATETIME] [--pinned] [--test] [--dry-run]
```

| Flag | Description |
|------|-------------|
| `--path PATH` | Path to the local run folder (required) |
| `--token TOKEN` | API token |
| `--expires-at DATETIME` | Expiry datetime in ISO 8601 format (e.g. `2026-01-01T00:00:00`). Defaults to server policy. |
| `--pinned` | Pin the run immediately to prevent automatic expiry. |
| `--test` | Mark the run as a test run (excluded from published reporting; fixed at creation). |
| `--dry-run` | Print the parsed API payload as JSON and exit without calling the API. |

The folder must contain these four files (see [Run folder layout](#run-folder-layout)):

```
system_desc.json
point.yaml
config.yaml
performance/result_summary.json
```

If the archive upload fails the run record is automatically deleted (rollback
to clean state). The run ID is printed on stderr on success; `runs create` has no
`--json` option.

**Example:**

```bash
endpoints-submission-cli runs create --path ./results/llama3_h100_c4
```

---

### runs get

Fetch full details of a single run.

```bash
endpoints-submission-cli runs get --run-id RUN_ID [--download-to DIR] [--token TOKEN] [-j]
```

| Flag | Description |
|------|-------------|
| `--run-id RUN_ID` | Run UUID (required) |
| `--download-to DIR` | Download the run archive into this directory as `<run-id>.tar.gz` |
| `--token TOKEN` | API token |
| `-j` / `--json` | Print raw JSON |

---

### runs delete

Delete a run record and its stored archive.

```bash
endpoints-submission-cli runs delete --run-id RUN_ID [--token TOKEN]
```

The archive is deleted first, then the run record. A 404 on the archive (no archive)
is ignored; any other archive error prints a warning and the command goes on to the
record.

> **Note:** The archive is deleted before the API checks the run's submissions. The API
> refuses to delete the record (HTTP 409) while the run is in an active submission, but
> protects the archive only when the submission is `FINALIZED` or `PUBLISHED`. Do not run
> this on a run in an active submission: withdraw the submission first
> (`submissions withdraw`).

---

### runs pin / runs unpin

Pin a run to prevent automatic expiry, or unpin it to restore normal expiry.

```bash
endpoints-submission-cli runs pin   --run-id RUN_ID [--token TOKEN]
endpoints-submission-cli runs unpin --run-id RUN_ID [--token TOKEN]
```

Pinned runs have `expires_at = null`. Unpin them when you no longer need to
keep them indefinitely.

---

## Submission commands

### Submission statuses

| Status | Set by | Meaning |
|---|---|---|
| `COMPLIANCE_CHECKING` | `submissions create` | Submission created and bundle uploaded; waiting for the lifecycle manager to hand it to review. |
| `WITHDRAWN` | `submissions withdraw`, or the lifecycle manager for non-response (Submission Rules §6.3) | Submission withdrawn. The record and the stored bundle are kept. |

Additional statuses set by the review workflow (server-side, not by the CLI):

| Status | Meaning |
|---|---|
| `REVIEW_PENDING` | Handed to review by the lifecycle manager, which stamps `compliance_passed_at` at that moment. Review deadlines run from there. |
| `FINALIZED` | Review complete; submission accepted. |
| `PUBLISHED` | Results published in the MLPerf leaderboard. |
| `WITHDRAWN_INCOMPLETE` | Withdrawn as incomplete by the review chair. |
| `EXPIRED` | A published Preview result that did not become Available within 180 days. |
| `SUPERSEDED` | A published result replaced by a later published submission. |

`submissions update` and `submissions remove-run` work only while a submission is
`COMPLIANCE_CHECKING` or `REVIEW_PENDING`. In any other status the API refuses the change
(HTTP 409).

---

### submissions list

List all submissions for your account.

```bash
endpoints-submission-cli submissions list [--token TOKEN] [-j]
```

---

### submissions create

Assemble and submit a new MLPerf rolling submission from one or more registered
runs. This command runs the full automated workflow:

1. Download run archives from the API.
2. Assemble the required [submission folder structure](#submission-folder-structure).
3. Run the Submission Checker — aborts if compliance errors are found.
4. Register the submission with the API (`POST /submissions`).
5. Upload the submission bundle (`GET /submissions/{id}/archive/upload-url`, then `PUT`).

Before step 1 it checks `--embargo-date`, asks for confirmation of `--provisional`, and
exits 1 if the installed CLI is too old for the API to accept the submission (see
[Version check](endpoints-cli/reference/architecture.md#version-check)).

The checker report is written to the current directory as
`submission_checker_<timestamp>.log`.

The submission stays `COMPLIANCE_CHECKING` until the lifecycle manager hands it to
review (`REVIEW_PENDING`) on its next run.

```bash
endpoints-submission-cli submissions create \
  --division    DIVISION \
  --scenario    SCENARIO \
  --availability AVAILABILITY \
  --run-ids     RUN_ID_1 \
  --run-ids     RUN_ID_2 \
  [--token TOKEN] \
  [--shared-src DIR ...] \
  [--shared-docs DIR ...] \
  [--system-power PATH] \
  [--provisional] \
  [--yes] \
  [--target-availability-date DATE] \
  [--embargo-date DATETIME] \
  [--dry-run] \
  [--test]
```

| Flag | Required | Description |
|------|----------|-------------|
| `--division` | yes | `standardized`, `serviced`, or `rdi` |
| `--scenario` | yes | `cop` (Client-on-Premises) or `con` (Client-over-Network) |
| `--availability` | yes | `available`, `preview`, or `rdi` |
| `--run-ids RUN_ID` | yes (repeatable) | Run UUID(s) to include; pass the flag once per run |
| `--token TOKEN` | no | API token |
| `--shared-src DIR` | no (repeatable) | Add the directory's contents to the bundle's shared `src/` (merged in, not nested) |
| `--shared-docs DIR` | no (repeatable) | Add the directory's contents to the bundle's shared `docs/` (merged in, not nested) |
| `--system-power PATH` | no | A local `system_power.json` used instead of the runs' copies; every run must be of the same system |
| `--provisional` | no | Request provisional publication (default: false). Results become publicly viewable on the visualizer during the next cohort with a `peer review pending` disclaimer. Prompts for confirmation before submitting |
| `--yes`, `-y` | no | Skip the `--provisional` confirmation prompt (for non-interactive use) |
| `--target-availability-date DATE` | no | `YYYY-MM-DD`; required when availability is `preview` |
| `--embargo-date DATETIME` | no | Embargo datetime, ISO 8601 with a time zone, e.g. `2026-12-01T16:00:00Z` (UTC) or `2026-12-01T08:00:00-08:00` (Pacific). A time without one is rejected. Must be in the future. Nothing is published before it. It can be moved later with `submissions update` but not added, so declare it here. |
| `--dry-run` | no | Assemble folder, run checker, print layout — exit without submitting. Skips the `--provisional` prompt and only warns when the CLI is out of date |
| `--test` | no | Mark the submission as a test submission (not a real results entry) |

The publication mode (Submission Rules §6.2) follows from `--provisional` and `--embargo-date`, and is fixed once the submission is created:

| `--provisional` | `--embargo-date` | Mode |
|---|---|---|
| no | no | Confidential review; published at the first publication date after finalization. |
| no | yes | Confidential review; the finalized result is held until the embargo date. |
| yes | either | Published during review with a `peer review pending` disclaimer, from the embargo date if one is given. |

If the bundle upload fails, the submission record is withdrawn (`DELETE /submissions/{id}`).

---

### submissions get

Fetch full details of a single submission, including embedded run records.

```bash
endpoints-submission-cli submissions get \
  --submission-id SUB_ID [--download-to DIR] [--token TOKEN] [-j]
```

`--download-to DIR` downloads the submission bundle into `DIR` as `<submission-id>.tar.gz`.

---

### submissions update

Update the run list or target availability date on an existing submission.

```bash
endpoints-submission-cli submissions update \
  --submission-id SUB_ID \
  [--token TOKEN] \
  [--run-ids RUN_ID] \
  [--target-availability-date DATE] \
  [--embargo-date DATETIME]
```

| Flag | Description |
|------|-------------|
| `--submission-id` | Submission UUID (required) |
| `--token TOKEN` | API token |
| `--run-ids RUN_ID` | Set the complete run UUID list. Repeatable — pass once per run. Runs not listed are removed. |
| `--target-availability-date DATE` | Target availability date (`YYYY-MM-DD`) |
| `--embargo-date DATETIME` | Embargo datetime, ISO 8601 with a time zone, e.g. `2026-12-01T16:00:00Z` (UTC) or `2026-12-01T08:00:00-08:00` (Pacific). A time without one is rejected. Moves an embargo declared at submission; one cannot be added to a submission created without one. A date in the past lifts the embargo. |

**When `--run-ids` is provided** the command runs a full rebuild:

1. GET the current submission to determine its division, availability and existing run list.
2. **Reject the update if it would add a run** (see below); log removed runs.
3. PATCH the DB with the new run list (and any metadata fields in the same call).
4. Download the remaining run archives (with progress bar).
5. Assemble the submission folder and run the Submission Checker — rollback and abort on errors.
6. Upload the bundle (`GET /submissions/{id}/archive/upload-url`, then `PUT`) — rollback and abort on errors.

**Rollback:** if any step 4–6 fails after the DB PATCH, the run list is restored to its original
value. Only the run list is restored; a `--target-availability-date` or `--embargo-date` sent
in the same update stays changed.

The rebuild uses only the run archives; content added at create with `--shared-src`,
`--shared-docs` or `--system-power` is not included.

> **`--run-ids` may only shrink the list.** MLPerf Endpoints Submission Rules §8 no longer
> provide a post-submission window for adding measurement points, so a list containing a run
> the submission does not already have is rejected after step 1, before anything is changed.
> Removals are still permitted.

**When only metadata flags are provided** (no `--run-ids`) the command is a DB-only PATCH —
no download, rebuild or archive upload occurs.

Providing no optional flags prints a warning and makes no API call.

---

### submissions withdraw

Withdraw a submission: `DELETE /submissions/{id}` sets its status to `WITHDRAWN` and
stamps `withdrawn_at`. The submission record and the stored bundle are kept.

```bash
endpoints-submission-cli submissions withdraw \
  --submission-id SUB_ID [--token TOKEN]
```

Withdrawing a submission that is already withdrawn fails (HTTP 409).

### submissions remove-run

Remove a run from an existing submission. If runs still remain, the bundle is
rebuilt, compliance-checked, and re-uploaded. The rebuild uses only the run archives;
content added at create with `--shared-src`, `--shared-docs` or `--system-power` is not
included.

```bash
endpoints-submission-cli submissions remove-run \
  --submission-id SUB_ID \
  --run-id RUN_ID \
  [--token TOKEN]
```

**Pipeline:**

1. `DELETE /submissions/{id}/runs/{run_id}` — register the removal.
2. Download remaining run archives — skipped if no runs remain.
3. Rebuild the submission folder — skipped if no runs remain.
4. Run the Submission Checker — exit 1 on errors; skipped if no runs remain.
5. Upload the bundle (`GET /submissions/{id}/archive/upload-url`, then `PUT`); skipped if no
   runs remain.

If no runs remain after removal, steps 2–5 are skipped and a warning is printed.

The removal is recorded first. If a later step fails, including the checker (for example
`point-count` after removing a point from a submission at the minimum), the command exits
1, the run stays removed from the submission record and the stored bundle is not updated.
The output still prints "Rolling back: re-adding run …" followed by "Rollback failed: …"; the
run is not re-added.

> **A withdrawn point cannot be replaced.** Submission Rules §8.1 lets a submitter withdraw a
> faulty measurement point during peer review, which is what this command does — but §8 no
> longer provides a window for adding points, so a submission that drops below the §5.3
> minimum point count (8 points; 7 when the C_max point is elected as the Offline point, or
> for agentic benchmarks) cannot be repaired by adding another. The Submission Checker
> reports the shortfall.

---

## Environment variable reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `PRISM_USER_API_TOKEN` | yes* | — | API key for the PRISM Submission API (`mlc_…`). Can be passed per-command with `--token` instead. |
| `MLPERF_API_BASE_URL` | no | `https://endpointsapi.mlcommons.org` | Base URL of the PRISM Submission API. |

\* Required unless `--token` is passed.

---

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | Command completed successfully |
| `1` | Error — authentication failure, API error, invalid input, or compliance check failure |
| `2` | Usage error — unknown option, missing required option, or bad option value |

`check-submission` exits `0` when the submission passes, `1` when it has errors (or
warnings, with `--strict`), and `2` on a usage error.

---

## Run folder layout

`runs create` expects a directory containing these files:

```
<run-folder>/
├── system_desc.json                  # §8.2 hardware/software description (required)
├── point.yaml                        # §8.3 Pareto-point disclosure (required)
│                                     #   ^ both authored by the submitter, not by endpoints
├── system_power.json                 # §4.5.2 power descriptor (Standardized; submitter-authored)
├── performance/result_summary.json   # Performance metrics (required)
├── accuracy/accuracy_results.json    # Per-dataset accuracy scores
├── config.yaml                       # Resolved benchmark configuration (required)
├── events.jsonl                      # Per-event log (largest file by far)
├── report.txt                        # Human-readable report
├── sample_idx_map.json               # Sample index mapping
├── metrics/final_snapshot.json       # Metrics snapshot
├── server_configs/                   # Optional; copied into the point's r<N>/
├── src/<implementation>/             # Merged into the bundle's shared src/ (README.md required)
└── documentation/                    # Merged into the bundle's shared docs/
```

This is the layout `mlcommons/endpoints` writes to its `report_dir` — `performance/`
exists when the performance phase ran, `accuracy/` when the accuracy phase ran, and
`--mode both` produces both. See
[run-folder layout](endpoints-cli/reference/run-folder-layout.md) for a captured example. Flat
layouts that put `result_summary.json` at the top level are not accepted by
`runs create`.

**`system_desc.json`** — §8.2 system description:

```json
{
  "system_name": "H100x8-vLLM",
  "shortened_system_name": "H100x8-vLLM",
  "system_availability_status": "Available",
  "availability_url": "https://example.com/h100x8",
  "system_category": "datacenter",
  "accelerator_model_name": "NVIDIA H100 SXM5 80GB",
  "accelerators_per_node": 8,
  "framework": "vllm==0.4.2",
  "submitter_org_names": "Acme Corp",
  ...
}
```

§8.2 requires `shortened_system_name` (at most 20 characters), `availability_url` when
the system is Available, and `target_availability_date` (`YYYY-MM-DD`) when it is
Preview. When it builds the bundle, the CLI overwrites `division` with `--division` and
`system_availability_status` with `--availability`, drops any `publication_status` or
`availability_status` key, and writes `--target-availability-date` into the description
when given.

**`config.yaml`** — benchmark run configuration:

```yaml
model_params:
  name: meta-llama/Llama-3.1-8B-Instruct
settings:
  load_pattern:
    type: concurrency
    target_concurrency: 4
endpoint_config:
  endpoints:
    - http://my-server:8000
  api_type: openai
```

**`result_summary.json`** — performance metrics from the run:

```json
{
  "duration_ns": 475700000000,
  "n_samples_completed": 2000,
  "ttft": { "avg": 80900000, "percentiles": { "50": 80500000, "99": 200000000 } },
  "output_sequence_lengths": { "avg": 50.0 }
}
```

**`point.yaml`** — the §8.3 Pareto-point disclosure for this run, validated by the
Submission Checker and copied into the bundle as written, except for the `shared_src` /
`shared_docs` keys described below:

```yaml
concurrency: 4
region: low_latency
dataset: cnn_dailymail

# §8.3 disclosure
division: Standardized
max_supported_concurrency: 1024
model_name: llama3_1-8b
model_precision: FP16
link_to_model: https://example.com/model
link_to_model_transformation: https://example.com/quantization
dataset_name: CNN/DailyMail
dataset_type: Performance
dataset_link: https://example.com/dataset

# Submission Rules §4.6 seed binding — the set is named here and its values used below
seed_set: A
target_cohort: 2026-10-C1

# §8.1 bundle-internal pointers; injected by the builder when absent
shared_src: src/trtllm
shared_docs: docs

runtime_settings:
  load_pattern: concurrency
  stream_all_chunks: true
  min_duration_ms: 1200000
  min_sample_count: 2000
  runtime:
    scheduler_rng_seed: 10487924139932647040
    sample_index_rng_seed: 586478644936801402
    model_seed: 9315206023656308754
warmup:
  duration_s: 60.0
  requests_issued: 40
  requests_completed: 40
  data_source: cnn_dailymail validation split
  concurrency: 4
  initialization_steps: [model loaded, kv-cache warmed]
  logs_retained: true
```

The CLI does **not** derive this from `config.yaml`. It used to, which silently produced
nulls for any disclosure field a harness did not happen to put in its config — and the
checker then rejected the bundle. `point.yaml` is now required and passed through
untouched, so the harness owns the disclosure. `config.yaml` is **required** beside it
(§8.1): the configuration the harness actually ran, shipped in `r<N>/` unchanged.

The one exception is `shared_src` / `shared_docs`. The builder fills these in when a
run does not declare them, because their referent — `src/<implementation>/`, the union
of every run's `src/` folder — does not exist until the builder assembles the bundle, so
no single run archive can name it. A value the run *does* declare is validated and never
overwritten; one that does not resolve fails the build. The keys are appended to the
file. A `point.yaml` in flow style or with several YAML documents cannot be appended to,
so the builder rewrites it, which drops comments and key order, and warns.

v1.0 also rotates the RNG seeds (Submission Rules §4.6). v0.7 fixed every seed at 42; a
v1.0 point names a published seed set and seeds `scheduler_rng_seed`,
`sample_index_rng_seed` and `model_seed` from it.

---

## Submission folder structure

`submissions create` assembles this structure automatically from run archives.
The [Submission Checker](../README.md) validates it before the submission is
registered:

```
<submitting_organization>/
└── <submission_id>/                       # assigned by MLC; one per submission
    ├── cli_metadata.json                  # which CLI built the bundle
    ├── src/                               # SHARED across the whole submission
    │   └── <implementation>/              # e.g. trtllm/, vllm/, sglang/
    │       ├── README.md                  # how to build/launch the SUT, reproduce a point
    │       └── <endpoint interface code, infra/cluster setup, client harness>
    │
    ├── docs/                              # SHARED across the whole submission
    │   ├── calibration.adoc               # if weight transformations applied (§3.3)
    │   ├── software_disclosure.md         # §8.4
    │   └── <additional documentation>
    │
    └── results/
        └── <system>/                      # e.g. H200-SXM-141GBx8_TRT/
            ├── system_power.json          # §4.5.2, one per system (when supplied)
            └── <benchmark_model>/         # e.g. deepseek-r1/, gpt-oss-120b/
                └── r<N>/                  # one PARETO POINT per concurrency (r1, r32, …)
                    ├── point.yaml                 # §8.3
                    ├── system_desc.json           # §8.2, one per point
                    ├── result_summary.json        # aggregate metrics (QPS, TPS, TTFT, TPOT)
                    ├── accuracy_results.json      # §6.6, when the point has accuracy results
                    ├── config.yaml                # benchmark configuration as run
                    ├── results.json               # request log, responses cut to ~10 KB
                    ├── report.txt
                    ├── sample_idx_map.json
                    ├── serving_config.json
                    ├── mlperf-system-info-*.json
                    ├── metrics/final_snapshot.json
                    └── server_configs/            # OPTIONAL, point-specific backend configs
```

Files below `r<N>/` from `results.json` down are copied from the run when the run has
them. `events.jsonl` stays in the run archive and is not copied into the bundle.

---

## Development

Development setup, tests, CI checks and releasing are in [CONTRIBUTING.md](../CONTRIBUTING.md).
