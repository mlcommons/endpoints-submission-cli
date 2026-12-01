# CLI → API mapping

This table maps each CLI command that calls the PRISM API to the endpoints it calls, in the
order they are called. `check-submission` and `install-skill` make no API calls, and
neither does `runs create --dry-run`.

Archive transfers use signed URLs. "PUT signed URL" and "GET signed URL" go straight to
object storage, not to the API, and carry no API key.

---

## Run commands

| CLI Command | Step | HTTP Method | Endpoint | Notes |
|---|---|---|---|---|
| `runs list` | 1 | GET | `/runs` | Returns list of run objects. |
| `runs create` | 1 | POST | `/runs` | Registers the run record. The payload includes `cli_version`. |
| | 2 | GET | `/runs/{run_id}/archive/upload-url` | Returns `{upload_url, expires_in}`. |
| | 3 | PUT | signed URL | Uploads the `.tar.gz` archive. |
| | (rollback) | DELETE | `/runs/{run_id}/archive` | Best-effort; only on upload failure. |
| | (rollback) | DELETE | `/runs/{run_id}` | Only on upload failure, after the archive delete attempt. |
| `runs get` | 1 | GET | `/runs/{run_id}` | |
| `runs get --download-to` | 2 | GET | `/runs/{run_id}/archive` | Returns `{download_url, expires_in}`. |
| | 3 | GET | signed URL | Saves `<run_id>.tar.gz`. |
| `runs delete` | 1 | DELETE | `/runs/{run_id}/archive` | 404 ignored; any other error is a warning and the command goes on. |
| | 2 | DELETE | `/runs/{run_id}` | |
| `runs pin` | 1 | PATCH | `/runs/{run_id}/pin` | Sets `pinned = true`, `expires_at = null`. |
| `runs unpin` | 1 | PATCH | `/runs/{run_id}/unpin` | Sets `pinned = false`, `expires_at` = now + 365 days. |

---

## Submission commands

| CLI Command | Step | HTTP Method | Endpoint | Notes |
|---|---|---|---|---|
| `submissions list` | 1 | GET | `/submissions` | Returns list of submission objects. |
| `submissions create` | 1 | GET | `/runs/{run_id}/archive` | Repeated for each `--run-ids` value, each followed by a GET of the signed URL. |
| | 2 | POST | `/submissions` | Registers the submission record. The payload includes `cli_version`. Skipped with `--dry-run`. |
| | 3 | GET | `/submissions/{id}/archive/upload-url` | |
| | 4 | PUT | signed URL | Uploads the bundle `.tar.gz`. |
| | (rollback) | DELETE | `/submissions/{id}` | Only on bundle-upload failure. Withdraws the submission (status `WITHDRAWN`). |
| `submissions get` | 1 | GET | `/submissions/{id}` | Query param `include_runs=true`. |
| `submissions get --download-to` | 2 | GET | `/submissions/{id}/archive` | Returns `{download_url, expires_in}`. |
| | 3 | GET | signed URL | Saves `<submission_id>.tar.gz`. |
| `submissions update` (run-ids) | 1 | GET | `/submissions/{id}` | Fetch current run list, division and availability. |
| | 2 | PATCH | `/submissions/{id}` | Sets `run_ids` (and any metadata fields). |
| | 3 | GET | `/runs/{run_id}/archive` | Repeated for each remaining run, each followed by a GET of the signed URL. |
| | 4 | GET | `/submissions/{id}/archive/upload-url` | |
| | 5 | PUT | signed URL | Uploads the rebuilt bundle. |
| | (rollback) | PATCH | `/submissions/{id}` | Restores the original `run_ids` if a step after 2 fails. |
| `submissions update` (metadata only) | 1 | PATCH | `/submissions/{id}` | Single call with only metadata fields. |
| `submissions withdraw` | 1 | DELETE | `/submissions/{id}` | Sets status `WITHDRAWN` and returns the submission. The stored bundle is kept. |
| `submissions remove-run` | 1 | DELETE | `/submissions/{id}/runs/{run_id}` | Returns the submission with its remaining run list. |
| | 2 | GET | `/runs/{run_id}/archive` | Repeated for each remaining run (skipped if none remain). |
| | 3 | GET | `/submissions/{id}/archive/upload-url` | Skipped if no runs remain. |
| | 4 | PUT | signed URL | Uploads the rebuilt bundle (skipped if no runs remain). |

---

## API refusals the CLI passes on

| Status | When |
|---|---|
| 400 | `POST /runs` or `POST /submissions` from a user who is not registered in any organization; `POST /submissions` or `PATCH /submissions/{id}` with `run_ids` the API does not know. |
| 401 / 403 | Bad or missing API key, or the object belongs to another user. The CLI raises `AuthError`. |
| 403 | `POST /submissions` or `PATCH /submissions/{id}` with runs not owned by a member of the user's organization. The CLI raises `AuthError` and prints `Authentication failed (HTTP 403)`, not the API's detail. |
| 409 | `PATCH /submissions/{id}`, `DELETE /submissions/{id}/runs/{run_id}` and the submission upload URL, unless the submission is `COMPLIANCE_CHECKING` or `REVIEW_PENDING`. |
| 409 | Run upload URL or `DELETE /runs/{run_id}/archive` when the run belongs to a `FINALIZED` or `PUBLISHED` submission. |
| 409 | `DELETE /runs/{run_id}` while the run is in a submission that is not `WITHDRAWN`, `WITHDRAWN_INCOMPLETE`, `EXPIRED` or `SUPERSEDED`. |
| 409 | `DELETE /submissions/{id}` on a submission already withdrawn. |
| 422 | `PATCH` with `embargo_date` on a submission that had no embargo at creation. |
| 426 | `POST /submissions` unless `cli_version` is on the latest release's major.minor. The CLI prints the API's message, which names the upgrade command. |

`submissions create` checks PyPI itself before downloading anything and exits 1 when the
API would answer 426; see [Version check](architecture.md#version-check).

---

## Calls to PyPI

The CLI also reads `https://pypi.org/pypi/endpoints-submission-cli/json` for its version
check; see [Version check](architecture.md#version-check).

---

## Authentication

All API calls send the token as the `X-API-Key` request header. The token is resolved in this order:

1. `--token` flag on the command line.
2. `PRISM_USER_API_TOKEN` environment variable.

A missing token raises `AuthError` and the CLI exits with code 1 before any API call is made.

The base URL is `MLPERF_API_BASE_URL`, default `https://endpointsapi.mlcommons.org`.

---

## Timeout profile

| Profile | Connect | Read | Write | Used for |
|---|---|---|---|---|
| `_API_TIMEOUT` | 10 s | 30 s | 30 s | All calls to the API, including the requests for signed URLs |
| `_UPLOAD_TIMEOUT` | 10 s | 120 s | 300 s | PUT of an archive to a signed URL |
| `_DOWNLOAD_TIMEOUT` | 10 s | 300 s | 30 s | GET of an archive from a signed URL |

All values are **idle timeouts** (time without a byte transferred), not wall-clock totals. A slow-but-steady transfer never times out; only a stalled connection does.
