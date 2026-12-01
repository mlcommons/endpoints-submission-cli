# Architecture

## Packages and entry points

One wheel, `endpoints-submission-cli`, ships three packages (`[tool.setuptools] packages` in
`pyproject.toml`):

| Package | What it is |
|---|---|
| `endpoints_submission_cli` | The CLI, its PRISM API client, the run-folder parser, the submission builder and the MCP server. |
| `submission_checker` | The rules §9.1 automated checks (`SubmissionChecker`), the file models, and the bundled seed sets and drafter list. |
| `submission_reviewer` | Hints for the rules §9.2 manual review. See [Submission reviewer](submission-reviewer.md). |

| Script | Entry point |
|---|---|
| `endpoints-submission-cli` | `endpoints_submission_cli.main:main` |
| `endpoints-submission-mcp` | `endpoints_submission_cli.mcp_server:main` (needs the `mcp` extra) |
| `endpoints-submission-reviewer` | `submission_reviewer.cli:main` |

`python -m endpoints_submission_cli` runs the same CLI as the `endpoints-submission-cli` script.

## Module map

Paths are under `src/endpoints_submission_cli/`.

| Module | Responsibility |
|---|---|
| `main.py` | Click group. Registers `runs`, `submissions`, `check-submission` and `install-skill`. `main()` calls `register_upgrade_notice()` before running the group. |
| `_http.py` | All HTTP plumbing. Base URL from `MLPERF_API_BASE_URL` (default `https://endpointsapi.mlcommons.org`). Token from `--token` or `PRISM_USER_API_TOKEN`, sent as `X-API-Key`. Three timeout profiles. 401/403 → `AuthError`; 426 → `APIError` carrying the API's upgrade message; other 4xx/5xx and network errors → `APIError`. `_put_to_signed_url` streams a file to a signed URL with no auth header. |
| `_version.py` | Installed CLI version, sent as `cli_version`. |
| `_version_check.py` | PyPI version check, upgrade notice and `REQUIRED_COMPONENTS`. See [Version check](#version-check). |
| `exceptions.py` | Exception classes. See [Exception hierarchy](#exception-hierarchy). |
| `formatting.py` | Shared cell formatters for Rich tables. |
| `truncation.py` | Trims the `responses` list of a results file to 10 KB. |
| `runs/api.py`, `submissions/api.py` | One function per endpoint. `create_run` and `create_submission` add `cli_version` to the payload. Archive uploads ask for a signed upload URL, then PUT the file to it; downloads ask for a signed download URL, then stream from it. |
| `runs/parser.py` | Reads `system_desc.json`, `point.yaml`, `config.yaml` and `performance/result_summary.json` (all required) and `system_power.json` (optional, gets a computed `derived` block). `benchmark_version` is `result_summary.git_sha` or `"unknown"`. `started_at` comes from `test_started_at` when it is a plausible epoch, otherwise now minus `duration_ns`. `build_archive` truncates `accuracy_results.json` responses in the archived copy. See [Run folder layout](run-folder-layout.md). |
| `submissions/builder.py` | Extracts run archives, validates each `system_desc.json` against `SystemDescription`, groups runs by system and model, and writes `<org>/<submission_id>/{src,docs,results}`: one `system_power.json` per system, one `r<N>/` per concurrency with `point.yaml`, `system_desc.json` (with `tps_utilization`), `result_summary.json`, `accuracy_results.json` and the run's other files. Adds `shared_src` / `shared_docs` to `point.yaml` when absent. Builds under `pending-submission-id` until `set_submission_id` renames it. Also builds the bundle archive. |
| `runs/formatters.py`, `submissions/formatters.py` | Rich tables and detail views. |
| `commands/common.py` | Token lookup, `--embargo-date` and `--provisional` checks, JSON output. `_run_submission_checker` runs `SubmissionChecker`, writes `submission_checker_<timestamp>.log` in the current directory, and raises `SubmissionCheckError` on errors. `_write_cli_metadata` writes `cli_metadata.json` inside `<submission_id>/`. |
| `commands/runs/` | `list`, `create`, `get`, `delete`, `pin`, `unpin`: one Click command per file. |
| `commands/submissions/` | `list`, `create`, `get`, `update`, `withdraw`, `remove-run`: one Click command per file. `create`, `update --run-ids` and `remove-run` download run archives, build, check and upload; see the flows below. |
| `commands/check_submission.py` | Runs the checker on a local directory. No API calls. |
| `commands/install_skill.py` | Copies the bundled skill to `~/.claude/skills/` (or `./.claude/skills/` with `--project`, or `--dest DIR`). Refuses to replace a different copy without `--force`. |
| `skills/mlperf-submissions/SKILL.md` | The Claude Code skill that `install-skill` copies. |
| `mcp_server.py` | See [MCP server](#mcp-server). |

`submission_checker` ships in the same wheel, not as an external package. The parser and
the builder use its layout constants, the parser its power summary and the builder its
`SystemDescription` model.

---

## Command flows

Archive transfers go through signed URLs. An upload is `GET …/archive/upload-url`, then a
PUT of the file to the returned URL. A download is `GET …/archive`, which returns a
`download_url`, then a GET of that URL. Neither signed-URL request carries the API key.

### `runs create`

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as runs create
    participant P as runs/parser.py
    participant A as PRISM API
    participant S as Object storage

    U->>CLI: runs create --path ./results/my_run
    CLI->>P: parse_run_folder(path)
    P-->>CLI: payload
    opt no system_power.json in the folder
        CLI-->>U: warning (a Standardized submission needs one)
    end
    opt --dry-run
        CLI-->>U: payload as JSON, exit 0
    end
    CLI->>A: POST /runs (payload + cli_version) → run_id
    CLI->>P: build_archive(path) → archive.tar.gz
    CLI->>A: GET /runs/{run_id}/archive/upload-url
    CLI->>S: PUT archive
    alt upload fails
        CLI->>A: DELETE /runs/{run_id}/archive (best-effort)
        CLI->>A: DELETE /runs/{run_id}
        CLI-->>U: error, exit 1
    end
    CLI-->>U: Run created: {run_id}
```

---

### `submissions create`

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as submissions create
    participant Py as PyPI
    participant A as PRISM API
    participant S as Object storage
    participant B as submissions/builder.py
    participant Ch as SubmissionChecker

    U->>CLI: submissions create --division ... --scenario ... --availability ... --run-ids ...
    CLI->>CLI: check --embargo-date, confirm --provisional (not with --yes or --dry-run)
    CLI->>Py: latest release
    alt CLI behind the latest major.minor
        CLI-->>U: upgrade message, exit 1 (a warning with --dry-run)
    end
    loop for each run_id
        CLI->>A: GET /runs/{run_id}/archive → download_url
        CLI->>S: GET download_url → archive
    end
    CLI->>B: build_submission_folder(...) under pending-submission-id
    CLI->>Ch: SubmissionChecker(org_dir).run()
    Ch-->>CLI: report (also written to submission_checker_<timestamp>.log)
    alt checker errors
        CLI-->>U: errors, exit 1
    end
    opt --dry-run
        CLI-->>U: folder tree, exit 0
    end
    CLI->>A: POST /submissions (+ cli_version) → submission_id
    CLI->>B: set_submission_id, write cli_metadata.json, create_bundle_archive
    CLI->>A: GET /submissions/{id}/archive/upload-url
    CLI->>S: PUT bundle
    alt upload fails
        CLI->>A: DELETE /submissions/{id} (status becomes WITHDRAWN)
        CLI-->>U: error, exit 1
    end
    CLI-->>U: Submission created: {id}
```

The `--embargo-date` check, the `--provisional` prompt (skipped with `--yes` or
`--dry-run`) and the version check all run before any download. If PyPI cannot be reached
(and the 24 h cache has no answer), the CLI carries on and the API makes the call. The
submission is left in `COMPLIANCE_CHECKING`; the lifecycle manager moves it on.

---

### `submissions update` and `submissions remove-run`

`update --run-ids` sends the new `run_ids` in a PATCH, and `remove-run` sends
`DELETE /submissions/{id}/runs/{run_id}`. Both then download the remaining run archives,
rebuild the bundle, run the checker and upload the bundle. The rebuild uses only the run
archives; content added at create with `--shared-src`, `--shared-docs` or `--system-power`
is not included.

If a step after the PATCH fails, `update` sends a second PATCH with the original
`run_ids` and exits 1. `remove-run` records the removal first. If a later step fails,
including the checker, it exits 1, the run stays removed from the record and the stored
bundle is not updated.

Steps: [usage/submissions.md](../usage/submissions.md#submissions-update). Endpoints:
[API mapping](api-mapping.md#submission-commands).

---

### `submissions withdraw`

One call, `DELETE /submissions/{id}`. The API sets the status to `WITHDRAWN`; the stored
bundle is kept.

---

### `check-submission`

Runs `SubmissionChecker` on a local directory and makes no API calls. It prints a table (or
`--json`), can write the report with `-o FILE`, and inside GitHub Actions
(`GITHUB_ACTIONS=true`) also emits annotations and a job summary. Exit code 0 is a pass,
1 is a failure (errors, or warnings with `--strict`), 2 is a usage error.

The seed sets and drafter list come from the bundled YAML files, or from the files named
by `MLPERF_ENDPOINTS_SEED_SETS` and `MLPERF_ENDPOINTS_APPROVED_DRAFTERS`. Every command
that runs the checker reads them: `check-submission`, `submissions create`,
`submissions update` and `submissions remove-run`.

---

## Version check

| Where | What happens |
|---|---|
| Every CLI run | `register_upgrade_notice()` reads the cached latest release from `~/.cache/endpoints-submission-cli/version_check.json` (kept 24 h). If the cache is stale, a background thread asks PyPI (3 s timeout). At exit it waits at most about 3.5 s for that answer, and if a newer release exists, prints one line to stderr. It never fails a command. |
| `submissions create` | Asks PyPI again, skipping the cache. If the CLI is behind the latest release's major.minor (`REQUIRED_COMPONENTS = 2`), it exits 1 before downloading anything (with `--dry-run`, it warns and goes on). If PyPI cannot be reached and the cache has no answer from the last 24 h, it carries on and leaves the check to the API. |
| API `POST /submissions` | Answers 426 unless `cli_version` is on the latest release's major.minor. The API caches the latest release for 300 s and lets requests through if it has never reached PyPI. |

The CLI sends `cli_version` in `POST /runs` and `POST /submissions`. Each bundle's
`cli_metadata.json` records the CLI that created the submission (`cli_version`) and the
one that built this bundle (`most_recent_cli_used`).

---

## MCP server

`endpoints-submission-mcp` (install with the `mcp` extra) serves one MCP tool per CLI
command over stdio: `check_submission`, `install_skill`, `list_runs`, `get_run`,
`download_run`, `create_run`, `delete_run`, `pin_run`, `unpin_run`, `list_submissions`,
`get_submission`, `download_submission`, `create_submission`, `update_submission`,
`remove_run_from_submission` and `withdraw_submission`.

Each tool runs `python -m endpoints_submission_cli …` in a subprocess with the server's own
interpreter, stdin closed and a 900 s timeout, so it does exactly what the installed CLI
does. Commands with `--json` return parsed JSON; the others return their printed text.
Tools are annotated as read-only or state-changing, and `withdraw_submission`,
`delete_run`, `update_submission` and `remove_run_from_submission` as destructive. When the
CLI's upgrade notice appears, the tool result says whether the API will still accept
`create_submission` from this version; the same message is added to the server's
instructions at startup.

---

## Exception hierarchy

```
Exception
├── APIError             — PRISM API or object-storage (signed URL) failure:
│   │                      4xx/5xx, 426 or network, including failed archive
│   │                      downloads and failed PUTs to a signed URL
│   └── AuthError        — 401/403 or missing token
├── ArchiveError         — the local archive cannot be opened for upload
├── RunFolderError       — missing or malformed files in the run folder
├── SubmissionBuildError — failure assembling the submission folder tree,
│                          including extracting a run archive
├── SubmissionCheckError — Submission Checker found compliance errors
└── TruncationError      — a results file's `responses` could not be cut under 10 KB
```

`AuthError` extends `APIError` so callers that only catch `APIError` also handle auth failures.
