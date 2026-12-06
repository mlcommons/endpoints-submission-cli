# endpoints-submission-cli

`endpoints-submission-cli` is the command-line tool for managing MLPerf Endpoints benchmark runs and rolling submissions against the PRISM Submission API. It registers benchmark runs, assembles submission bundles, runs the submission checker, and uploads the bundles. It also checks a submission folder locally (`check-submission`).

---

## Quick start

```bash
# Install
pip install endpoints-submission-cli

# Authenticate
export PRISM_USER_API_TOKEN=mlc_your_token_here

# Register a benchmark run
endpoints-submission-cli runs create --path ./results/my_run

# Create a submission from that run
endpoints-submission-cli submissions create \
  --division standardized \
  --scenario cop \
  --availability available \
  --run-ids <run-id>
```

---

## Documentation

| Document | Description |
|---|---|
| [Getting started](getting-started.md) | Install, configure, and authenticate |
| [Usage: runs](usage/runs.md) | All run commands with flags and examples |
| [Usage: submissions](usage/submissions.md) | All submission commands with flags and examples |
| [Run folder layout](reference/run-folder-layout.md) | What `runs create` reads from a run folder |
| [API mapping](reference/api-mapping.md) | CLI command → HTTP endpoint reference |
| [Architecture](reference/architecture.md) | Module map and command flow diagrams |
| [Submission reviewer](reference/submission-reviewer.md) | §9.2 review hints on review PRs: checks, CLI, running on review PRs |

An older single-page version of these docs is at [../endpoints-submission-cli.md](../endpoints-submission-cli.md).

Development setup, CI checks and releasing are in [CONTRIBUTING.md](../../CONTRIBUTING.md).

---

## Command overview

```
endpoints-submission-cli
├── check-submission  Validate a submission folder (§9.1)
├── install-skill     Install the Claude Code skill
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

The package installs two more commands:

- `endpoints-submission-mcp` — MCP server that exposes the CLI commands as tools (needs the `mcp` extra: `pip install 'endpoints-submission-cli[mcp]'`).
- `endpoints-submission-reviewer` — §9.2 review hints; see [Submission reviewer](reference/submission-reviewer.md).
