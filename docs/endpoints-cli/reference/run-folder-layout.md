# Endpoints run folder layout

What `mlcommons/endpoints` writes to `report_dir` for a single benchmark run, and
how `endpoints-submission-cli runs create` consumes it.

Captured from an accuracy + performance run (`benchmark from-config --mode both`)
of `mlcommons/endpoints` @ `3614f36`.

## Layout

```
<report_dir>/
├── config.yaml                       # resolved BenchmarkConfig, as run          [written always]
├── report.txt                        # human-readable summary                    [written always]
├── events.jsonl                      # one JSON object per event (see size note) [written always]
├── sample_idx_map.json               # sample index -> dataset row mapping        [written always]
├── performance/
│   └── result_summary.json           # performance metrics                       [performance phase]
├── accuracy/
│   └── accuracy_results.json         # per-dataset accuracy scores               [accuracy phase]
└── metrics/
    ├── final_snapshot.json           # aggregator end-of-run snapshot            [written always]
    └── .ready                        # zero-byte completion sentinel             [written always]
```

Phase directories are created only for the phases that ran:

| Invocation | `performance/` | `accuracy/` |
|---|---|---|
| `--mode perf` (default) | yes | no |
| `--accuracy-only` | no | yes |
| `--mode both` | yes | yes |

An agentic benchmark run with inline accuracy (`accuracy_config.eval_method:
agentic_inference_inline` on the performance dataset) also writes `accuracy/accuracy_results.json`
in `--mode perf`, with one `dataset_type: performance` entry: the point's inline accuracy. The
checker requires it at every point of an agentic frontier (`agentic-accuracy-inline`), so keep it in
every run folder; it is not an accuracy run for `accuracy-coverage`. When a point's accuracy comes from
a separate `--accuracy-only` run, which has no inline score, `submissions create` adds the performance
run's inline entry to that run's `accuracy_results.json`.

## Sizes

From a 60 s, 16-concurrency run issuing 1,200 samples:

| File | Size | Scales with |
|---|---|---|
| `events.jsonl` | **46 MB** | samples x events per sample |
| `sample_idx_map.json` | 100 KB | samples issued |
| `metrics/final_snapshot.json` | 28 KB | fixed |
| `performance/result_summary.json` | 20 KB | fixed (histogram buckets) |
| `accuracy/accuracy_results.json` | 8 KB | datasets scored |
| `config.yaml`, `report.txt` | 4-8 KB | fixed |

`events.jsonl` dominates and grows with the run. A 600 s pareto point produces
several hundred MB, so `runs create` archives can be large.

## Key fields

`performance/result_summary.json`:

```
version, git_sha, test_started_at, n_samples_issued, n_samples_completed,
n_samples_failed, n_samples_succeeded, n_samples_dropped, duration_ns, state,
complete, ttft, tpot, latency, output_sequence_lengths, input_sequence_lengths,
legacy_loadgen_window_duration_ns, qps, tps, finish_reason_counts, run_config
```

`ttft` / `tpot` / `latency` / `*_sequence_lengths` are stat blocks of
`{total, min, max, median, avg, std_dev, percentiles, histogram}`. Percentile keys
are decimal strings — `"50.0"`, `"90.0"`, `"99.9"` — **not** `"50"` / `"90"`.

`accuracy/accuracy_results.json`:

```
{"osl_tokenization_s": float,
 "accuracy_scores": [ {dataset_name, extractor, ground_truth_column, score,
                       unit_samples, num_repeats, total_samples, duration_s,
                       complete, dataset_type, response_counts,
                       output_sequence_lengths, osl_tokenize_s}, ... ]}
```

`accuracy_scores` is a **list** of per-dataset entries; index it by `dataset_name`.

## What the CLI needs that endpoints does NOT write

The submitter authors these files and puts them in `report_dir` before `runs create`:

| File | Needed | Content |
|---|---|---|
| `system_desc.json` | required | System description, flat schema per rules §8.2 |
| `point.yaml` | required | Measurement point disclosure, rules §8.3 |
| `system_power.json` | optional | Provisioned-power descriptor, rules §4.5.2. A Standardized submission needs one per system, and `submissions create` reads it only from the uploaded run archives (or `--system-power`). `runs create` warns when it is missing. |

`runs create` fails if `system_desc.json`, `point.yaml`, `config.yaml` or
`performance/result_summary.json` is missing.

When it builds a submission, the CLI also picks up these optional entries from a run folder:
`src/` and `documentation/` (merged into the submission's shared `src/` and `docs/`),
`server_configs/`, `serving_config.json`, `results.json` and `mlperf-system-info-*.json`.

## Consumption by `runs create`

| Payload field | Source |
|---|---|
| `system_info` | `system_desc.json` (submitter-authored) |
| `point_config` | `point.yaml` (submitter-authored) |
| `system_power` | `system_power.json` plus a computed `derived` block; omitted when the file is absent |
| `config` | `config.yaml` |
| `result_summary` | `performance/result_summary.json` |
| `benchmark_version` | `result_summary.git_sha`, or `"unknown"` when absent |
| `started_at` / `finished_at` | `result_summary.test_started_at` + `duration_ns` |
| `cli_version` | the installed CLI version |
| `expires_at`, `pinned`, `is_test` | the `--expires-at`, `--pinned` and `--test` flags, when given |

`started_at` is `test_started_at` when that is a plausible Unix time (seconds,
milliseconds, microseconds or nanoseconds, landing in 2020–2100). Otherwise, for example
when it is 0, the parser uses `now() - duration`: the window length is right, but its
position is the upload time, not the run time.

Everything else in the folder, including `accuracy/` and `events.jsonl`, reaches the server
inside the uploaded archive rather than the JSON payload. `events.jsonl` dominates the
archive (46 MB of a 48 MB run folder above; roughly 3 MB compressed).

This layout is the **only** one accepted. A flat folder with `result_summary.json` at
the top level is rejected:

```
Run folder error: ... is missing required file(s): performance/result_summary.json
```

In the run archive, only `accuracy_results.json` (at any depth) has its `responses` list
truncated; every other file, including a `results.json`, is archived as is. If the folder
has a `run_metadata.json`, its archived copy gets `run_date` set to the date of
`started_at`.

## From run archive to submission bundle

`submissions create` builds the submission from the uploaded run archives, not from the
local folder. Each concurrency becomes an `r<N>/` point directory (a performance run and
an accuracy run at the same concurrency share one), laid out as shown under
[`submissions create`](../usage/submissions.md#submissions-create). When bundling, the
builder truncates `responses` in `results.json` and in `accuracy_results.json`.
`events.jsonl`, `metrics/.ready` and `run_metadata.json` are not copied into the bundle.
