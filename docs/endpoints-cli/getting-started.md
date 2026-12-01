# Getting started

## Requirements

- Python 3.10 or later

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install endpoints-submission-cli
```

To work on the CLI itself (editable install, tests, linting), see
[CONTRIBUTING.md](../../CONTRIBUTING.md).

Verify:

```bash
endpoints-submission-cli --version
endpoints-submission-cli --help
```

---

## Authentication

### PRISM API token

Commands that call the API need an API key obtained from `PRISM` in `mlc_…` format. `check-submission`, `install-skill` and `runs create --dry-run` do not. Supply the key once as an env var or pass `--token` per command:

```bash
# Persistent (recommended — add to shell profile)
export PRISM_USER_API_TOKEN=your_token_here

# Per-command override
endpoints-submission-cli runs list --token mlc_your_token_here
```

Every command that calls the API takes both the env var and the `--token` flag. The flag takes precedence when both are set.

---

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `PRISM_USER_API_TOKEN` | — | API key. Required unless `--token` is passed. |
| `MLPERF_API_BASE_URL` | `https://endpointsapi.mlcommons.org` | Base URL of the PRISM Submission API. Override only for dev/staging environments. |

Add to your shell profile for a persistent setup:

```bash
export PRISM_USER_API_TOKEN=mlc_your_token_here
```

---

## First command

List your runs to verify connectivity and authentication:

```bash
endpoints-submission-cli runs list
```

Expected output (Rich table; long model names are cut to 24 characters):

```
                                                            Runs
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃ ID                                   ┃ Model                    ┃ Concurrency ┃ Started At          ┃ Finished At         ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ d5d9873e-5eca-4f8d-a487-4be1cb8b440c │ meta-llama/Llama-3.1-8B… │           4 │ 2025-04-10 09:00:00 │ 2025-04-10 09:20:00 │
└──────────────────────────────────────┴──────────────────────────┴─────────────┴─────────────────────┴─────────────────────┘
```

Use `-j` for machine-readable JSON:

```bash
endpoints-submission-cli runs list -j | jq '.[].id'
```

---

## End-to-end example

```bash
# 1. Register a benchmark run from a local result folder
endpoints-submission-cli runs create --path /results/llama3_h100_c4
# → Run created: d5d9873e-5eca-4f8d-a487-4be1cb8b440c
RUN_ID=d5d9873e-5eca-4f8d-a487-4be1cb8b440c

# 2. Create a submission
endpoints-submission-cli submissions create \
  --division standardized \
  --scenario cop \
  --availability available \
  --run-ids $RUN_ID
# → Submission created: a1b2c3d4-…
SUB_ID=a1b2c3d4-e5f6-7890-abcd-ef1234567890

# 3. Withdraw if needed
endpoints-submission-cli submissions withdraw --submission-id $SUB_ID
```

---

## Version checks

The CLI prints a one-line notice when a newer release is on PyPI, and `submissions create`
exits 1 when the installed version is too old for the API to accept the submission. See
[Version check](reference/architecture.md#version-check) for the details.

Upgrade with `pip install --upgrade endpoints-submission-cli`.

See [usage/runs.md](usage/runs.md) and [usage/submissions.md](usage/submissions.md) for complete command references.
