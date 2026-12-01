## Contributing

The best way to contribute to the MLCommons is to get involved with one of our many project communities. You can find more information about getting involved with MLCommons [here](https://mlcommons.org/community/). 

Generally we encourage people to become MLCommons members if they wish to contribute to MLCommons projects, but outside pull requests are very welcome too.

Regardless of whether you are a member, your organization (or you as an individual contributor) needs to sign the MLCommons Contributor License Agreement (CLA). Please submit your GitHub username to the [MLCommons Subscription form](https://mlcommons.org/community/subscribe/) to start that process.

MLCommons project work is tracked with issue trackers and pull requests. Modify the project in your own fork and issue a pull request once you want other developers to take a look at what you have done and discuss the proposed changes. Ensure that cla-bot and other checks pass for your pull requests.

## Development

Related repositories:
[mlperf-endpoints-api](https://github.com/mlcommons/mlperf-endpoints-api) (the PRISM API
the CLI calls),
[endpoints-lifecycle-manager](https://github.com/mlcommons/endpoints-lifecycle-manager)
(moves submissions through review) and
[endpoints_policies](https://github.com/mlcommons/endpoints_policies) (the rules).

Set up with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

Run the same checks CI runs (`.github/workflows/ci.yml`):

```bash
uv run pytest                               # tests, on Python 3.10, 3.11 and 3.12 in CI
uv run ruff check src                       # lint
uv run mypy                                 # type check, strict mode, src/ only
uv run --extra docs sphinx-build -W docs docs/_build/html   # API docs; warnings fail
```

Format with `uv run ruff format`. CI does not check formatting, but the pre-commit hooks
in `.pre-commit-config.yaml` run `ruff-format` and `ruff-check --fix`. Install them once
with `uvx pre-commit install`.

`src/submission_checker/cli.py` is not installed as a command. The installed entry point
for the checker is `endpoints-submission-cli check-submission`.

`tests/packaging/test_wheel_contents.py` builds a wheel with `uv build` and checks its
contents. It is skipped when `uv` is not on `PATH`.

`pyproject.toml` lists every package by name under `[tool.setuptools] packages`, and data
files ship only if they match a `[tool.setuptools.package-data]` glob (`data/*.yaml`,
`skills/*/SKILL.md`). A new subpackage or data file that is not covered is left out of the
wheel while tests run from the source tree still pass. Add it to `pyproject.toml`, and add
files the installed tools need to the list in the wheel-contents test.

## Releasing

Releases go to PyPI from `.github/workflows/publish.yml`. Publishing a GitHub Release
starts it.

1. Merge the changes to `main`.
2. Create a GitHub Release with a new tag `v<version>` on the commit to release, e.g.
   `v1.6.2.0`, and publish it.
3. The workflow then:
   - checks the tag is `v` plus a valid version, is not already on PyPI, is newer than
     every version on PyPI and every other `v*` tag, and is the only `v*` tag on its
     commit (setuptools-scm could build a stray second tag's version instead);
   - builds the sdist and wheel with `uv build`. setuptools-scm takes the version from
     the tag, and the job fails if the file names do not carry it;
   - uploads to PyPI with Trusted Publishing, from the `pypi` environment.

Pre-release tags such as `v1.6.1.1a1` go through the same workflow. pip installs a
pre-release only when asked (`pip install --pre`).

If a check fails, nothing reaches PyPI. For a stray tag, delete it and re-run the
workflow; otherwise publish a new release with a correct tag.

## Version scheme

Versions have four numbers, e.g. `1.6.1.0`. The API refuses `POST /submissions` with 426
unless the CLI is on the latest release's major.minor (the first two numbers). It reads the
latest release from PyPI and caches it for 300 s. `submissions create` runs the same check
itself before downloading anything.

So a major or minor bump forces every submitter to upgrade before their next submission,
within about five minutes of the release reaching PyPI. A bump of the third or fourth number
only prints an upgrade notice.

The number of compared parts is `REQUIRED_COMPONENTS`. It must be the same in the CLI
(`src/endpoints_submission_cli/_version_check.py`) and in the API
(`app/cli_version.py` in mlperf-endpoints-api). Change both together.

## Bundled data

The checker ships two data files that change between releases.

**`src/submission_checker/data/seed_sets.yaml`** is a copy of `seedset.yaml` in
[mlcommons/endpoints_policies](https://github.com/mlcommons/endpoints_policies). When
`seedset.yaml` changes on that repo's `main`, its `mirror-seed-sets` workflow opens a PR
here on branch `seed-sets/<cohort>`. To update by hand, copy everything from the
`cohort:` line down, as that workflow does. Either way, keep every older set and its
`cohorts:` list: a submission stays bound to its set, and a missing set fails the check.

**`src/submission_checker/data/approved_drafters.yaml`** is transcribed from the
"Approved Checkpoints and Speculative-Decoding Heads" section of
`examples/10_Agentic_Inference/README.md` in
[mlcommons/endpoints](https://github.com/mlcommons/endpoints), plus the entries carried over
from legacy submissions. Each entry records the cohort it was approved in
(`approved_cohort`).

After either file changes, merge and release. The checker uses the copy bundled with the
installed CLI, so a new seed set or drafter is rejected until submitters upgrade. Until
then, a submitter can point `MLPERF_ENDPOINTS_SEED_SETS` or
`MLPERF_ENDPOINTS_APPROVED_DRAFTERS` at a newer file.

`submission_checker/data/messages.yaml` and
`submission_reviewer/data/reviewer_thresholds.yaml` ship the same way, as package data.

`messages.yaml` holds each rule's message text and the rules section it prints (`spec`).
Edit it when a rule's section moves in the rules.
