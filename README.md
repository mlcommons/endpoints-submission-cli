# MLCommons Endpoints Submission Tools

A Python package for managing MLPerf Endpoints benchmark submissions. It installs three commands:

- **`endpoints-submission-cli`** — registers benchmark runs, assembles submission bundles,
  runs the compliance checks, and uploads submissions through the PRISM API.
  `endpoints-submission-cli check-submission` validates a submission folder against the
  §9.1 automated checks, before or after upload (see [Submission checker](#submission-checker)).
- **`endpoints-submission-mcp`** — an MCP server that exposes the CLI's commands as tools
  (see [Using with Claude](#using-with-claude)).
- **`endpoints-submission-reviewer`** — §9.2 review hints for a submission
  (see [Submission reviewer](docs/endpoints-cli/reference/submission-reviewer.md)).

Full usage docs are in [docs/endpoints-cli/](docs/endpoints-cli/README.md).

Related repositories: the PRISM API the CLI calls
([mlperf-endpoints-api](https://github.com/mlcommons/mlperf-endpoints-api)), the lifecycle
manager that moves submissions through review
([endpoints-lifecycle-manager](https://github.com/mlcommons/endpoints-lifecycle-manager)),
and the rules the checker enforces
([endpoints_policies](https://github.com/mlcommons/endpoints_policies)).

---

## Installation

**With pip:**

```bash
pip install endpoints-submission-cli
```

**From source (editable):**

```bash
pip install -e ".[dev]"
```

**With [uv](https://github.com/astral-sh/uv):**

```bash
uv sync --extra dev
```

---

# endpoints-submission-cli

## Requirements

- Python 3.10 or later

## Authentication

Commands that call the PRISM API need a token in `mlc_…` format. `check-submission`,
`install-skill` and `runs create --dry-run` do not. Supply it as an env var or pass
`--token` per command:

```bash
# Persistent (add to shell profile)
export PRISM_USER_API_TOKEN=mlc_your_token_here

# Per-command override
endpoints-submission-cli runs list --token mlc_your_token_here
```

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `PRISM_USER_API_TOKEN` | — | API key. Required unless `--token` is passed. |
| `MLPERF_API_BASE_URL` | production API | PRISM API base URL. Override only for testing. |
| `MLPERF_ENDPOINTS_SEED_SETS` | bundled file | Seed-set file for the checker (see [Seed binding](#seed-binding-submission-rules-46)). Read by every command that runs it: `check-submission`, `submissions create`, `update` and `remove-run`. |
| `MLPERF_ENDPOINTS_APPROVED_DRAFTERS` | bundled file | Approved-drafter list for the checker (see [Speculative decoding](#speculative-decoding-294)). Read by the same commands. |

Add to your shell profile for a persistent setup:

```bash
export PRISM_USER_API_TOKEN=mlc_your_token_here
```

## Quick start

```bash
# 1. Verify connectivity
endpoints-submission-cli runs list

# 2. Register a benchmark run from a local result folder
endpoints-submission-cli runs create --path /results/llama3_h100_c4
# → Run created: d5d9873e-5eca-4f8d-a487-4be1cb8b440c
RUN_ID=d5d9873e-5eca-4f8d-a487-4be1cb8b440c

# 3. Create a submission (assembles, checks, uploads; the lifecycle manager starts review)
endpoints-submission-cli submissions create \
  --division standardized \
  --scenario cop \
  --availability available \
  --run-ids $RUN_ID
# → Submission created: a1b2c3d4-…
SUB_ID=a1b2c3d4-e5f6-7890-abcd-ef1234567890

# 4. Withdraw if needed
endpoints-submission-cli submissions withdraw --submission-id $SUB_ID
```

### Adding shared `src/` and `docs/` content

`src/` and `docs/` are shared across a whole submission (§8.1) and are assembled from each
run folder's `src/` and `documentation/`. For content outside the runs, pass
`--shared-src DIR` or `--shared-docs DIR` to `submissions create`; see
[Adding shared src/ and docs/ content](docs/endpoints-cli/usage/submissions.md#adding-shared-src-and-docs-content).

## Command reference

```
endpoints-submission-cli
├── check-submission  Validate a submission folder (§9.1)
├── install-skill     Install the Claude Code skill (see below)
├── runs
│   ├── list        List all runs
│   ├── create      Register a run from a local folder
│   ├── get         Fetch run details
│   ├── delete      Delete a run and its archive
│   ├── pin         Pin a run (prevent expiry)
│   └── unpin       Restore normal expiry
└── submissions
    ├── list        List all submissions
    ├── create      Create a submission from runs (full pipeline)
    ├── get         Fetch submission details
    ├── update      Update run list or metadata
    ├── withdraw    Withdraw a submission
    └── remove-run  Remove a run from a submission
```

Use `--help` on any command for full flag details:

```bash
endpoints-submission-cli submissions create --help
```

## Using with Claude

Two ways to let Claude drive the CLI. Both ship in the package.

**Claude Code skill.** Teaches Claude the commands, to use `--json`, and to confirm
every write (upload, create, withdraw, delete) with you first. It runs the CLI through
Claude Code's shell:

```bash
endpoints-submission-cli install-skill            # ~/.claude/skills/mlperf-submissions/
endpoints-submission-cli install-skill --project  # ./.claude/skills/ for this project only
endpoints-submission-cli install-skill --dest DIR # DIR/mlperf-submissions/; not with --project
```

The skill is versioned with the CLI. After upgrading, run `install-skill --force` to
replace the installed copy with the matching version. Without `--force` it refuses to
overwrite a copy that differs from this version's, including one you have edited.

**MCP server.** For any MCP client, including ones without a shell. Every command is
a tool:

| Tool | Command | Annotated |
|---|---|---|
| `check_submission` | `check-submission` | read-only |
| `list_runs`, `get_run` | `runs list`, `runs get` | read-only |
| `list_submissions`, `get_submission` | `submissions list`, `submissions get` | read-only |
| `download_run`, `download_submission` | `runs get` / `submissions get --download-to` | writes a local file |
| `install_skill` | `install-skill` | writes a local file |
| `create_run`, `pin_run`, `unpin_run` | `runs create`, `runs pin`, `runs unpin` | changes PRISM |
| `create_submission` | `submissions create` | changes PRISM |
| `update_submission`, `remove_run_from_submission` | `submissions update`, `submissions remove-run` | destructive |
| `withdraw_submission`, `delete_run` | `submissions withdraw`, `runs delete` | destructive, irreversible |

Clients use the annotations to decide what to confirm with you. `create_run` and
`create_submission` take `dry_run`. A provisional submission also needs
`confirm_public_provisional=true`, which stands in for the CLI's own yes/no prompt.
Auth comes from the server's environment, so no tool takes a token. A test fails if
the CLI gains a command or option that no tool reaches.

```bash
claude mcp add mlperf -e PRISM_USER_API_TOKEN=mlc_... \
  -- uvx --from 'endpoints-submission-cli[mcp]' endpoints-submission-mcp
```

Or install the extra yourself with `pip install 'endpoints-submission-cli[mcp]'` and
run `endpoints-submission-mcp`, which serves over stdio. The `list_*`, `get_*`
and `check_submission` tools run the installed CLI with `--json` and return what it prints.
The other tools return the CLI's text output as `{"output": ...}`, with an `upgrade`
field when the installed CLI is out of date.

---

# Submission checker

`endpoints-submission-cli check-submission` validates a submission folder against the
§9.1 automated compliance checks. `submissions create` runs the same checks before it
uploads.

## Usage

### Check a submission

```bash
endpoints-submission-cli check-submission /path/to/submission
```

The path may be a `<submission_id>/` directory (the level holding `results/` and
`docs/`, §8.1) or the submitting organisation's directory above it. An organisation
directory works only when exactly one directory below it holds `results/`; otherwise
`required-dir` fails.

**Options:**

| Flag | Description |
|------|-------------|
| `--strict` | Treat warnings as errors (exit 1 on any warning) |
| `--quiet` / `-q` | Hide INFO-level results |
| `--json` / `-j` | Print the full report as JSON to stdout instead of the table |
| `--output FILE` / `-o FILE` | Write the full report as JSON to *FILE* |
| `--annotate` / `--no-annotate` | Emit GitHub Actions annotations and a job summary. Default: on when `$GITHUB_ACTIONS` is `true` |

The published seed sets (Submission Rules §4.6) and approved drafters (§2.9.4) default
to the copies bundled with the package. To check against newer files, set
`$MLPERF_ENDPOINTS_SEED_SETS` or `$MLPERF_ENDPOINTS_APPROVED_DRAFTERS` to their paths.

**Exit codes:** `0` = passed, `1` = one or more errors (or warnings with `--strict`), `2` = usage error.

### Native client reports and disabled warmup

The checker accepts the client's native accuracy report, including when
`accuracy_scores` is embedded in `results.json`:

```json
{"accuracy_scores": [{"dataset_name": "swe_bench", "score": 0.935,
                      "unit_samples": 200, "num_repeats": 1}]}
```

Entries are checked separately by dataset name. Legacy dataset-keyed mappings
remain supported. Native `unit_samples` and `num_repeats` feed the existing
sample-count and repeat checks; a report-level `average_accuracy` does not
replace per-dataset scores. Model recognition does not supply missing accuracy
thresholds or approve speculative-decoding drafters.

Summary percentile keys such as `"90"` and `"90.0"` are equivalent. Conflicting
values for equivalent keys are rejected. Parsing never rewrites measured files.

For a run with no warmup, declare:

```yaml
warmup:
  duration_s: 0
  requests_issued: 0
  requests_completed: 0
  data_source: "none; warmup disabled"
  concurrency: 0
```

Zero concurrency is accepted only when all three duration/request values are
zero. Such a declaration needs no warmup request logs. Active warmup still
requires positive concurrency and retains the log-disclosure checks.

## Required Files in submission structure

Layout as of `mlcommons/endpoints_policies` PR #119: there is no per-system file — every
Pareto point carries its own `system_desc.json`.

```
<submitting_organization>/
└── <submission_id>/
    ├── src/
    │   └── <implementation>/         # §8.1 — README.md + endpoint interface code
    │       └── README.md
    ├── docs/                         # calibration, software disclosure, …
    └── results/
        └── <system>/
            ├── system_power.json      # §4.5.2 — one per system; REQUIRED for Standardized
            └── <model_name>/
                └── r<N>/             # one directory per concurrency level
                    ├── point.yaml            # §8.3 measurement-point disclosure
                    ├── system_desc.json      # §8.2 — per point since PR #119
                    ├── result_summary.json   # aggregate metrics
                    ├── accuracy_results.json # §6.6 accuracy results
                    ├── config.yaml           # benchmark configuration as run
                    └── server_configs/       # OPTIONAL, submitter-defined
```

`src/` and `docs/` are shared across the whole submission; each `point.yaml` names them
via `shared_src` and `shared_docs`, which must resolve to a directory under the
submission root (§9.1).

## What gets checked

### Structure

| Rule | Spec | Description |
|------|------|-------------|
| `path-exists` | §8.1 | Submission root directory exists |
| `required-dir` | §8.1 | `results/` and `docs/` present; names the v0.7 layout when it finds `pareto/` or `documentation/` |
| `src-dir` | §8.1 | `src/` present with at least one implementation directory |
| `src-readme` | §8.1 | Each `src/<implementation>/` has a `README.md` |
| `system-results-dir` | §8.1 | At least one `results/<system>/` directory exists |
| `benchmark-model-dir` | §8.1 | At least one benchmark-model directory per system |
| `point-dirs` | §8.1 | At least one `r<N>/` Pareto-point directory per model |
| `measurement-points-present` | §8.1 | Every `r<N>/` carries a `point.yaml` |
| `config-file-present` | §8.1 | Every `r<N>/` carries a `config.yaml` that is a YAML mapping |
| `point-dirname-concurrency` | §8.1 | `r<N>/` name matches the declared concurrency (warn) |
| `result-summary-present` | §8.1 | `result_summary.json` exists for each point |
| `point-rules-skipped` | §8.3 | A point whose `point.yaml` is missing or invalid skips the rules that read it (warn) |
| `shared-path-resolution` | §9.1 | `shared_src` / `shared_docs` resolve under the submission root |

### System description (§8.2)

| Rule | Spec | Description |
|------|------|-------------|
| `system-description-present` | §8.2 | Every point has a `system_desc.json` |
| `system-description-valid` | §8.2 | It parses against the `SystemDescription` schema |
| `system-description-consistency` | §8.5 | Every point of a frontier describes the same system (parallelism, `disaggregated`, `batch`, `tps_utilization`, `config_summary` and `config_summary_notes` may vary by point) |
| `model-name-valid` | §3.2 | `point.yaml`'s `model_name` is exactly one of the round's supported models, spelled canonically |
| `model-name-consistency` | §8.1 | It is exactly the results directory name; warns when no point declares a name |
| `max-concurrency-declared` | §5.4, §9.1 | Reports the declared `max_supported_concurrency` (C_max). A missing value fails `system-description-valid`; C_max ≤ 32 fails `region-computation` |
| `tps-utilization` | §8.2 | Equals `system_tps / max(system_tps)` over the point's own frontier, within 0.1 |
| `power-descriptor` | §4.5.2, App. E | `system_power.json` present per system and valid under Appendix E.7; optional for RDI and Serviced. `cooling` must match §8.2; a `system_node_ensemble_id` that `system_desc.json` does not describe is a warning |
| `power-estimated` | §4.5.2, App. D | "MLC Estimated Power": an Appendix D value reaches the total (warn) |

> The benchmark model name is read from **`point.yaml`** (§8.3), and from nowhere else.
> Policies PR #130 removed `model_name` from §8.2's `system_desc.json` table and template,
> and §8.5 now sources a result ID's `model_id` from the point's disclosure. A
> `system_desc.json` that still carries `model_name` or `model_id` parses, but the value
> decides nothing — a point that declares no name is incomplete, and
> `point-disclosure-complete` reports it.
>
> The name must be written in canonical form, which is also its directory name:
> `llama3_1-8b`, `gpt-oss-120b`, `deepseek-r1`, `kimi-k3`, `qwen3_6-35b-a3b` or
> `deepseek-v4_1-flash`. The checker does not rewrite it, so
> `llama3.1-8b` fails `model-name-valid`, and the error names the spelling to use.

`system_power.json` follows **Appendix E** (policies PR #126 at `0e83c26`): one entry per set of
identical nodes, and every power figure written as a sourced value —
`{"value_w": 1100, "source_type": "vendor_spec", "source": "https://..."}`. The source
types are `vendor_spec`, `publication`, `public_statement` and `mlc_default`; a
submitter's own assertion is not one, and fails to load.

§4.5.2's power model, as Appendix E.5 computes it:

```
System Power = Major + Other + Published_node_power + Scale_out_switch_power
Major        = Σ component_sum sets: nodes × (CPU + Accelerator + Scale-up)
               + scale-out NICs, where counted
Other        = overhead_fraction × Major      (0.30 liquid, 0.50 air — from `cooling`)
Published    = Σ published_system sets: nodes × published node power
               + Σ node_scaling sets: P_rack × (Y / N)
```

Details that are easy to get wrong:

- **Two terms sit outside the overhead base.** A published node figure already carries
  that node's cooling and power-supply overhead, and rack switch power is wall power.
  Scale-out **NICs**, by contrast, are major components and take the overhead.
- **NICs are counted exactly when node power comes from the formula.** The formula has
  no NIC term, so a multi-node `component_sum` system must set `nics.counted`; a
  published node figure is assumed to include them, and counting them again is an
  error unless `excluded_from_published_power` evidences the exclusion.
- **On a system mixing both paths, NICs go only on the formula-built nodes.**
  `nics.counted` is one flag per system, so it cannot say which sets it means; the
  published sets get NICs too only where `excluded_from_published_power` is given.
- **`required_bandwidth_tbps` is the NICs' sum (E.4).** Declaring less is an error,
  since it would admit fewer switches; declaring more is a warning, and the switches
  must still cover it.
- **`scale_out.present` must fit the node count (E.4).** `false` on several nodes is
  an error where nothing joins them (every set built from components with scale-up
  `none`), and a warning otherwise, since the descriptor cannot show that a scale-up
  network or a published node spans the nodes. `true` on a single node is a warning.
- **A declared figure governs, and only its own sourcing tags the result.**
  `declared_provisioned_power` replaces the computed total; the component block beneath
  it is a cross-check, so its defaults do not set "MLC Estimated Power" and its gaps do
  not reject it.
- **Absent values are filled from Appendix D where one can be chosen mechanically**:
  accelerator TDP by model (D.3), CPU TDP by architecture and core count (D.2, with the
  cores read from §8.2's `node_types`), and scale-out NICs and reference switches by
  cabling (D.4). Scale-up has no fallback, because D.1's two references depend on the
  link protocol. Anything filled in sets the estimated tag; anything with no default,
  where it reaches the total, is an error.
- **`cooling` must agree with §8.2's.** A system description whose node types are
  cooled differently counts as air-cooled, the conservative reading.
- **A submitter's `computed` block is checked, not trusted.** Where it disagrees with
  the recomputation, E.7 rejects the descriptor rather than silently correcting it.
  `provisioned_power_kw` is rounded once, to two decimal places.

#### Per-point normalisation (§4.5.3)

Provisioned power is fixed per system, but each point is normalised by the power of the
**whole nodes it engages**:

```
point_power_kw = Σ_s P_s × (Y_s / N_s)  +  S × (Σ Y_s / Σ N_s)
```

`P_s` is node set `s`'s share of provisioned power (overhead and counted NICs included),
`N_s` its `nodes_provisioned`, and `S` the scale-out switch power. `Y_s` comes from the
point's optional `nodes_used` in `point.yaml`:

```yaml
nodes_used:
  - system_node_ensemble_id: 0
    nodes: 16
```

Without `nodes_used` a point is normalised by the full provisioned power, which is also
always the answer for a single node. Each point must also be **maximally engaged**: its
own `system_desc.json` must run `DP = floor(A_provisioned / A_replica)` replicas, where
`A_replica = TP × PP × EP`. A point that runs fewer declares why:

```yaml
dp_shortfall:
  dp_actual: 3
  dp_formula: 4
  reason: "a fourth TP=16 replica needs one NVLink domain; the remaining 16 GPUs span two"
```

| Rule | Spec | Description |
|------|------|-------------|
| `nodes-used` | §4.5.3, §8.3 | Each entry names exactly one node set, `1 ≤ nodes ≤ N_s`, and the declared nodes hold the accelerators the point's parallelism engages (more than needed is a warning) |
| `maximal-engagement` | §4.5.3 | `DP = floor(A_provisioned / A_replica)`, or a matching `dp_shortfall` (warned for peer review). Disaggregated serving is left to peer review. Warns when no parallelism is declared, when accelerators per node are unknown, or when a `dp_shortfall` is declared but not needed |
| `metric-consistency-tps-per-kw` | §4.5.3 | Stored `system_tps_per_kw`, where present, matches `system_tps / point_power_kw` |

Choices the rules leave open, made here conservatively:

- **`declared_provisioned_power` with several node sets** does not split into per-set
  shares, so it is scaled by the largest engaged fraction of any set. With one set this
  is exactly §4.5.3's `provisioned_power_kw × (Y / N)`.
- **Accelerators per node** come from the set's `accelerator.count_per_node`, or from
  §8.2's `node_types` where the set is on a published path and has no components block.
- **Heterogeneous systems** declare parallelism for the whole system, so the checker
  verifies only that the declared nodes together hold the engaged accelerators.
- **`dp_shortfall` key names** (`dp_actual`, `dp_formula`, `reason`) are this checker's;
  §8.3 lists the contents but not the names.

### Regions (§5)

By default, `C_min` is derived from the lowest submitted concurrency and Ultra Low
Concurrency coverage remains 1–32. Following policies PR #150, submitters may instead
set top-level `"c_min_override": 32` (for example) in each point's `system_desc.json`.
The override must be a JSON integer from 1 through 32 matching a submitted concurrency
point. Every point on a system/model frontier must declare the same value, or all must
omit it; `null`, strings, floats, and booleans are invalid. Different frontiers may use
different values. The CLI preserves declarations when building bundles and rejects
inconsistent or unmeasured overrides.

With an override, Ultra Low Concurrency spans 1–C_min. It may contain additional
submitter's-choice points, and any point in that range may supply its one required
accuracy result. For measurements at 16 and 32, choosing 32 puts both in Ultra Low;
choosing 16 puts only 16 there. Other region boundaries use the selected C_min.
Duration allowances remain 600 seconds at concurrency 1–32 (§6.2).
The 10 % margin above `C_max` does not satisfy High Concurrency coverage.

Declarations are fixed once peer review starts. This checker validates one bundle;
enforcing changes against a previously reviewed submission requires submission-history
validation by the service or reviewers.

| Rule | Spec | Description |
|------|------|-------------|
| `region-basis` | §5.4 | Reports whether `C_min` was derived or explicitly overridden; warns and skips the region checks when C_max cannot be read |
| `c-min-override` | §5.4 | Override is a consistent integer in 1–32 matching a submitted point |
| `region-computation` | §5.5 | `(C_max, C_min)` is a valid input to the reference algorithm |
| `concurrency-in-range` | §9.1 | Each concurrency falls in a valid region, margin included |
| `region-declared` | §8.3 | Declared `region` is one of the spec's values |
| `region-placement` | §8.3 | Declared region matches the computed one (warn) |
| `offline-declared` | §5.7 | `offline` is `dedicated`, `elected`, or `none` |
| `offline-point-present` | §5.7 | Exactly one Offline point, `elected` sitting on the C_max point — or **none at all** for an agentic benchmark, which §5.7 says "neither requires nor may include" one |
| `offline-ordering` | §5.7.2 | Offline beats C_max on throughput (2% tolerance) and concurrency (warn) |
| `ultra-low-concurrency-coverage` | §5.4 | At least one point in 1–32 by default, or 1–C_min with an override |
| `low-concurrency-coverage` | §9.1 | At least one point in the Low Concurrency region |
| `med-concurrency-coverage` | §9.1 | At least one point in the Medium Concurrency region |
| `high-concurrency-coverage` | §9.1 | At least one point in the High Concurrency region |
| `point-count` | §5.3 | 7–32 measurement points; 8 with a dedicated Offline run; 7 for an agentic benchmark |
| `benchmark-type-consistency` | §6.1, §8.5 | Every point on a frontier declares the same `load_pattern`, since one frontier is one benchmark |
| `point-cap` | §5.6 | Point count does not exceed 32 |

### Measurement points (§8.3, §6)

| Rule | Spec | Description |
|------|------|-------------|
| `point-config-valid` | §8.3 | `point.yaml` parses against the `PointConfig` schema |
| `point-disclosure-complete` | §8.3 | Every required §8.3 disclosure field is present |
| `load-pattern` | §6.1 | `load_pattern` is `concurrency` or `agentic_inference`, with a positive level |
| `streaming-config` | §6.5 | Reports client IPC chunk forwarding; either flag value is accepted and neither proves server streaming |
| `point-duration` | §6.2 | Steady-state window's issue-time span (the whole run when the point reports no window) meets the minimum for the point's concurrency, independent of region and `c_min_override`: 600 s at concurrency 1–32, otherwise 1,200 s, or 2,400 s for agentic (warn) |
| `steady-state-valid` | §4.4 | `status`, `verdict` and gating `state` use the spec's vocabulary |
| `steady-state-consistency` | §4.4 | The reported status agrees with the window it describes |
| `steady-state-basis` | §4.4 | Which basis supplies the official result; flags a missing `steady_state` block, fallbacks and drift (warn) |
| `min-query-count` | §6.4 | `n_samples_completed` meets the full dataset size, for the ten datasets the checker lists; other datasets, including the agentic ones, are not checked |
| `warmup-present` | §6.3.3 | Warmup declaration present; concurrency zero is valid only with zero duration and request counts |
| `warmup-logs-retained` | §6.3.2 | Warmup log retention declared when warmup was performed (warn) |
| `warmup-salt` | §6.3.1 | Warns when the warmup salt is enabled |
| `config-consistency-dataset` | §9.1 | All points use the same dataset |
| `config-consistency-model` | §9.1 | All points declare the same `model_name` |

### Seed binding (Submission Rules §4.6)

| Rule | Spec | Description |
|------|------|-------------|
| `seed-set-consistency` | §9.1 | Every point records the same seed set |
| `seed-set-membership` | §9.1 | The bound set is one MLCommons published |
| `seed-runtime-match` | §2.1.1 | The RNG seeds equal the bound set's values; warns on the v0.7 seed names |
| `target-cohort` | Submission Rules §4.6 | `target_cohort` matches `YYYY-MM-C0` / `YYYY-MM-C1` |
| `seed-set-adoption` | Submission Rules §4.6 | `target_cohort` falls inside the set's four-cohort adoption window |
| `seed-set-registry` | Submission Rules §4.6 | Warns when the seed-set file itself cannot be read |

### Speculative decoding (§2.9.4)

| Rule | Spec | Description |
|------|------|-------------|
| `approved-drafter` | §2.9.4 | The declared drafter is on the benchmark's published list |
| `drafter-approval-lead-time` | §2.9.4 | Approved at least two cohorts before `target_cohort` |
| `drafter-list-registry` | §2.9.4 | Warns when the drafter list itself cannot be read |

The approved list ships as data (`src/submission_checker/data/approved_drafters.yaml`),
transcribed from the agentic reference README's "Approved Checkpoints and
Speculative-Decoding Heads" (mlcommons/endpoints `examples/10_Agentic_Inference`): the
Kimi K3 DSpark heads, and the native heads of the approved DeepSeek-V4.1-Flash and
Qwen3.6-35B-A3B checkpoints. It also carries the native MTP heads of the approved
DeepSeek-R1 checkpoints and the GPT-OSS-120B EAGLE3 head, carried over from legacy
submissions. Each is weight-identified by its Hugging Face revision
(`weight_checksum: git-sha1:<revision>`), which a point's `speculative_decoding` block must
declare to match. A benchmark with no entry has no approved drafter, so speculative
decoding stays disallowed for it (§2.9.4). Point `$MLPERF_ENDPOINTS_APPROVED_DRAFTERS`
at a newer published list.

All six initial drafter approvals are recorded against `2026-09-C1`: the reference
README published them on 2026-09-10 (endpoints#494) and 2026-09-30 (endpoints#519), before
the `2026-10-C0` publication, and §2.9.4 records an approval against the cohort in which the
list is published. (Counted from the next publication date instead, the DeepSeek-V4.1-Flash
entry would be `2026-10-C0`.) The two-cohort approval lead time makes their earliest eligible
target cohort `2026-10-C1`. The DeepSeek-R1 and GPT-OSS-120B heads, carried over from
legacy submissions, are recorded with them in `2026-09-C1`, so they are also eligible from
`2026-10-C1`.
Approval cohorts are recorded per drafter, so future additions can carry later
cohorts in the same registry.

The published sets ship as data (`src/submission_checker/data/seed_sets.yaml`), mirrored
from the policies repo's `seedset.yaml`. Each set lists its own `cohorts:`, the
Submission Rules §4.6 four-cohort adoption window starting at the cohort it was published
for. Older sets stay in the file so a submission remains bound to its set. A set without that list gets the
window derived from the file's `cohort-id`, which names the newest set's cohort. Point
`$MLPERF_ENDPOINTS_SEED_SETS` at a newer file to check against a set published after
this release.

### Metrics (§9.1, §4.1)

| Rule | Spec | Description |
|------|------|-------------|
| `result-file-valid` | §8.3 | `result_summary.json` parses against `PointSummary` |
| `metric-consistency-duration` | §9.1 | `duration_ns` > 0 |
| `metric-consistency-accounting` | §9.1 | `completed + failed == issued`; skipped when `n_samples_issued` is 0 |
| `metric-consistency-output-tokens` | §9.1 | `total_output_tokens` ≥ 0 |
| `metric-consistency-system-tps` | §9.1 | Stored `system_tps` matches the derived value |
| `metric-consistency-tpot-p90` | §9.1 | Reported TPOT P90 present, finite, strictly positive; a dedicated Offline run is exempt (§5.7.1, §6.5) |
| `metric-consistency-tps-per-user` | §9.1 | Stored `tps_per_user` matches `1000 / tpot_p90_ms`; not applied to a dedicated Offline run |
| `metric-consistency-tps-per-kw` | §4.5.3 | Stored `system_tps_per_kw`, where present, matches `system_tps / point_power_kw` — see [per-point normalisation](#per-point-normalisation-453) |
| `agentic-metric-consistency` | §4.1 | `e2e_avg_interactivity` is derivable from its reported inputs: the per-turn sums, or the client's `output_sequence_lengths.total / (latency.total / 1e9)` when no sample failed (latency is in nanoseconds) |

### Accuracy (§4.3, §6.6)

| Rule | Spec | Description |
|------|------|-------------|
| `accuracy-present` | §6.6 | At least one model in the submission carries accuracy results |
| `accuracy-coverage` | §4.3, §5.3 | Exactly one accuracy result in each of the four mandatory bands, plus the Offline point (N=5; N=4 for an agentic benchmark, which has none). A result at any other point is an error, and one result cannot fill two bands |
| `accuracy-valid` | §6.6 | `accuracy_results.json` parses correctly, with at most one `dataset_type: performance` entry |
| `accuracy-sample-count` | §4.3 | Issued sample count meets the model's minimum (from MLPerf Inference v6.0) |
| `accuracy-gate` | §4.3 | Score meets the benchmark quality target (MLPerf Inference v6.0 targets). A null, incomplete or non-finite score is an error; a model with no targets, or an unnamed scalar score, is a warning |
| `agentic-accuracy` | §3.2 | The agentic model is one the reference implementation publishes thresholds for, and they are not TBD; otherwise a warning, and the agentic gates do not run |
| `agentic-accuracy-inline` | §4.3 | Inline accuracy clears the model's floor at **every** point |
| `agentic-accuracy-swebench` | §4.3 | The **mean** of the N SWE-bench results clears the model's floor; individual results need not |
| `agentic-osl-range` | §4.3 | Full-run OSL per-turn mean falls inside the model's range |

### Agentic benchmarks

§5.3, §5.7 and §9.1 apply differently to agentic benchmarks: the point minimum is 7
(as for a single-turn frontier that elects its C_max point as Offline) rather than 8, accuracy is required at 4 points rather than 5, and an agentic
submission "neither requires nor may include" an Offline point (§5.7).

§8.3 has no field naming the benchmark type. The checker reads it from §6.1's load
pattern instead — the reference implementation names its fixed-concurrency agentic
scheduler `agentic_inference`, and that is the only agentic signal in any file a
submission carries:

```yaml
runtime_settings:
  load_pattern: agentic_inference
```

A frontier is one benchmark (§8.5), so every point must agree; `benchmark-type-consistency`
reports points that do not, and a frontier that disagrees is read as single-turn, which
keeps the Offline requirement in force rather than letting one mislabelled point switch
it off.


An accuracy run (SWE-bench, or a non-agentic benchmark's datasets) is **required** once
per mandatory region, not at every point, and §4.3 makes `N` "a fixed count, not a floor":
`accuracy-coverage` asks for exactly one result in each of the four mandatory bands (plus
the Offline point for a non-agentic benchmark). A second result in a band, or one at a
submitter's-choice point, is an error — the two look the same on disk. The inline score
the client writes for every performance run (`dataset_type: performance`) is not an
accuracy run: an `accuracy_results.json` holding only that entry counts toward no band,
and for an agentic benchmark it is required at every point (below). Without an override,
a point at concurrency ≤ 32 above `C_min` may lie in Ultra Low and another concurrency
region. Its result fills only one region,
using the same assignment for coverage and the multi-turn mean. The exception is
§5.7.2's elected `C_max` point, which counts once as its region point and once as the
Offline result. The gates below then judge every result present.

Accuracy is gated differently too. §4.3's single-turn gate folds every dataset of a point into one
sample-weighted score per metric; the agentic benchmarks gate three quantities that do
not reduce that way, so for a recognised agentic model it stands down in favour of the
three rules above:

| Quantity | Source | Aggregation |
|---|---|---|
| Inline accuracy | the `dataset_type: performance` entry in the accuracy results (named `performance` by the client) | **per point** — every submitted point must report one and clear it; a point without one is an error. Submit each point's `accuracy_results.json` as the client writes it |
| SWE-bench accuracy | `swe_bench` in the accuracy results | **mean-of-4** across the mandatory regions (§4.3's multi-turn branch) |
| OSL per-turn mean | `output_sequence_lengths_full_run.output_sequence_lengths.avg` in `result_summary.json` | per point, against a range |

The OSL field is resolved explicitly and never falls back to the windowed
`output_sequence_lengths` block, which has the same shape and a different value.

Thresholds come from the reference implementation's Agentic Inference example, which
§3.2 makes the authority. All three agentic models — Kimi K3 (`kimi-k3`),
Qwen3.6-35B-A3B (`qwen3_6-35b-a3b`) and DeepSeek-V4.1-Flash (`deepseek-v4_1-flash`) —
have published thresholds. A recognised model whose thresholds are TBD there would get
a warning and no gating, rather than a pass.

Both agentic scorers report a fraction in [0, 1], which is always rescaled to a
percentage; a value outside that range is an error, never read as a percentage already.
The SWE-bench mean takes one value per mandatory band: a result outside the four bands
is left out, and a band with several results is averaged into one value, with a warning
(`accuracy-coverage` rejects such a frontier in any case).

## Programmatic API

```python
from pathlib import Path

from submission_checker import SubmissionChecker

checker = SubmissionChecker(Path("/submissions/acme_corp"))
report = checker.run()

if report.passed:
    print("All checks passed")
else:
    for result in report.errors:
        print(f"[{result.rule}] {result.message}")
```

The path may be a `<submission_id>/` directory or the organisation directory above a
single submission. `SubmissionChecker` also takes `seed_sets_path` and
`approved_drafters_path` to use files other than the bundled ones. The `Report` object
also exposes `report.warnings` and serialises via `report.model_dump_json()`.

---

## Development

To work from a source checkout:

```bash
uv sync --extra dev   # or: pip install -e ".[dev]"
uv run pytest
```

Development setup, CI checks, releasing, and updating the bundled `seed_sets.yaml` and
`approved_drafters.yaml` are in [CONTRIBUTING.md](CONTRIBUTING.md).
