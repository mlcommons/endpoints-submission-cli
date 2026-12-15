# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the submissions command group."""

from __future__ import annotations

import contextlib
import datetime
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from endpoints_submission_cli import _pauses
from endpoints_submission_cli.commands import common
from endpoints_submission_cli.exceptions import APIError, SubmissionCheckError
from endpoints_submission_cli.main import app
from endpoints_submission_cli.submissions.builder import PENDING_SUBMISSION_ID
from tests.endpoints_submission_cli.conftest import (
    RUN_ID,
    SUBMISSION_ID,
    SUBMISSION_OUT,
)

TOKEN = "mlc_test"
_TOKEN_ARGS = ["--token", TOKEN]

_PR_URL = "https://github.com/mlcommons/submissions/pull/42"
_PR_NUMBER = 42

_runner = CliRunner()


def _flat(output: str) -> str:
    """Output with whitespace collapsed, so Rich's line wrapping doesn't split a phrase."""
    return " ".join(output.split())


def _run_app(*args: str) -> None:
    """Invoke the app and assert exit code 0."""
    result = _runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output


@pytest.mark.unit
class TestSubmissionsList:
    def test_list_success(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.list_submissions",
            return_value=[SUBMISSION_OUT],
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                _run_app("submissions", "list", *_TOKEN_ARGS)

    def test_list_json_flag(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.list_submissions",
            return_value=[SUBMISSION_OUT],
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(app, ["submissions", "list", "-j", *_TOKEN_ARGS])
        assert result.exit_code == 0
        assert SUBMISSION_ID in result.output

    def test_list_api_error_exits_1(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.list_submissions",
            side_effect=APIError("fail"),
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(app, ["submissions", "list", *_TOKEN_ARGS])
        assert result.exit_code == 1

    def test_list_no_token_exits_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PRISM_USER_API_TOKEN", raising=False)
        result = _runner.invoke(app, ["submissions", "list"])
        assert result.exit_code == 1


@pytest.mark.unit
class TestSubmissionsListContents:
    def _list(self, rows) -> str:
        with patch("endpoints_submission_cli.submissions.api.list_submissions", return_value=rows):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(
                    app, ["submissions", "list", *_TOKEN_ARGS], env={"COLUMNS": "160"}
                )
        assert result.exit_code == 0, result.output
        return result.output

    def test_shows_each_submissions_systems_and_model_datasets(self) -> None:
        row = {
            **SUBMISSION_OUT,
            "systems": ["B200", "GB300"],
            "model_datasets": [
                {"model": "qwen3_6-35b-a3b", "dataset": "agentic_coding"},
                {"model": "deepseek-ai/DeepSeek-R1", "dataset": None},
            ],
        }
        out = self._list([row])
        assert "System" in out and "Model · Dataset" in out
        for text in ("B200", "GB300", "qwen3_6-35b-a3b ·", "agentic_coding"):
            assert text in out
        # A run without a point.yaml has no dataset: the model alone.
        assert "deepseek-ai/DeepSeek-R1" in out and "DeepSeek-R1 ·" not in out

    def test_an_api_without_them_shows_a_dash(self) -> None:
        row = {k: v for k, v in SUBMISSION_OUT.items() if k not in ("systems", "model_datasets")}
        out = self._list([row])
        assert "System" in out


@pytest.mark.unit
class TestSubmissionsGet:
    def test_get_success(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.get_submission", return_value=SUBMISSION_OUT
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                _run_app("submissions", "get", "--submission-id", SUBMISSION_ID, *_TOKEN_ARGS)

    def test_get_json_flag(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.get_submission", return_value=SUBMISSION_OUT
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(
                    app,
                    ["submissions", "get", "--submission-id", SUBMISSION_ID, "-j", *_TOKEN_ARGS],
                )
        assert result.exit_code == 0
        assert SUBMISSION_ID in result.output

    def test_get_api_error_exits_1(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.get_submission", side_effect=APIError("404")
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(
                    app,
                    ["submissions", "get", "--submission-id", SUBMISSION_ID, *_TOKEN_ARGS],
                )
        assert result.exit_code == 1

    def test_get_download_to_saves_archive(self, tmp_path: Path) -> None:
        archive = tmp_path / f"{SUBMISSION_ID}.tar.gz"
        with patch(
            "endpoints_submission_cli.submissions.api.get_submission", return_value=SUBMISSION_OUT
        ):
            with patch(
                "endpoints_submission_cli.submissions.api.download_submission_archive",
                return_value=archive,
            ) as mock_dl:
                with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                    result = _runner.invoke(
                        app,
                        [
                            "submissions",
                            "get",
                            "--submission-id",
                            SUBMISSION_ID,
                            "--download-to",
                            str(tmp_path),
                            *_TOKEN_ARGS,
                        ],
                    )
        assert result.exit_code == 0
        mock_dl.assert_called_once_with(TOKEN, SUBMISSION_ID, tmp_path)
        assert "Archive saved to" in result.output

    def test_get_download_api_error_exits_1(self, tmp_path: Path) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.get_submission", return_value=SUBMISSION_OUT
        ):
            with patch(
                "endpoints_submission_cli.submissions.api.download_submission_archive",
                side_effect=APIError("download failed"),
            ):
                with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                    result = _runner.invoke(
                        app,
                        [
                            "submissions",
                            "get",
                            "--submission-id",
                            SUBMISSION_ID,
                            "--download-to",
                            str(tmp_path),
                            *_TOKEN_ARGS,
                        ],
                    )
        assert result.exit_code == 1


@pytest.mark.unit
class TestSubmissionsUpdate:
    _OLD_RUN_ID = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"

    def test_update_run_ids(self, tmp_path: Path) -> None:
        """--run-ids triggers full rebuild pipeline; update_submission called with new run list."""
        # Removing _OLD_RUN_ID and keeping RUN_ID: §8 permits withdrawing a point,
        # not adding one, so the desired list must be a subset of the current one.
        current_sub = {
            **SUBMISSION_OUT,
            "run_ids": [self._OLD_RUN_ID, RUN_ID],
            "pr_number": _PR_NUMBER,
        }
        updated_sub = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        # These commands pass submission_id to the builder, so the rebuilt tree
        # carries the real id rather than the placeholder.
        (fake_sub_dir / SUBMISSION_ID).mkdir(exist_ok=True)
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission",
                    return_value=updated_sub,
                ) as mock_patch:
                    with patch(
                        "endpoints_submission_cli.runs.api.download_run_archive",
                        return_value=fake_archive,
                    ):
                        with patch(
                            "endpoints_submission_cli.commands.submissions.update.build_submission_folder",
                            return_value=fake_sub_dir,
                        ):
                            with patch(
                                "endpoints_submission_cli.commands.submissions.update._run_submission_checker"
                            ):
                                with patch(
                                    "endpoints_submission_cli.commands.submissions.update.create_bundle_archive",
                                    return_value=fake_bundle,
                                ):
                                    with patch(
                                        "endpoints_submission_cli.submissions.api.upload_submission_archive"
                                    ):
                                        _run_app(
                                            "submissions",
                                            "update",
                                            "--submission-id",
                                            SUBMISSION_ID,
                                            "--run-ids",
                                            RUN_ID,
                                            *_TOKEN_ARGS,
                                        )
        mock_patch.assert_called_once_with(TOKEN, SUBMISSION_ID, {"run_ids": [RUN_ID]})

    def test_update_run_ids_merge_failure_rolls_back(self, tmp_path: Path) -> None:
        """A rebuild failure rolls back the DB PATCH with the original run IDs."""
        # Removing _OLD_RUN_ID and keeping RUN_ID: §8 permits withdrawing a point,
        # not adding one, so the desired list must be a subset of the current one.
        current_sub = {
            **SUBMISSION_OUT,
            "run_ids": [self._OLD_RUN_ID, RUN_ID],
            "pr_number": _PR_NUMBER,
        }
        updated_sub = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        # These commands pass submission_id to the builder, so the rebuilt tree
        # carries the real id rather than the placeholder.
        (fake_sub_dir / SUBMISSION_ID).mkdir(exist_ok=True)

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission",
                    return_value=updated_sub,
                ) as mock_patch:
                    with patch(
                        "endpoints_submission_cli.runs.api.download_run_archive",
                        return_value=fake_archive,
                    ):
                        with patch(
                            "endpoints_submission_cli.commands.submissions.update.build_submission_folder",
                            return_value=fake_sub_dir,
                        ):
                            with patch(
                                "endpoints_submission_cli.commands.submissions.update._run_submission_checker"
                            ):
                                result = _runner.invoke(
                                    app,
                                    [
                                        "submissions",
                                        "update",
                                        "--submission-id",
                                        SUBMISSION_ID,
                                        "--run-ids",
                                        RUN_ID,
                                        *_TOKEN_ARGS,
                                    ],
                                )
        assert result.exit_code == 1
        assert mock_patch.call_count == 2
        mock_patch.assert_any_call(TOKEN, SUBMISSION_ID, {"run_ids": [RUN_ID]})
        mock_patch.assert_any_call(TOKEN, SUBMISSION_ID, {"run_ids": [self._OLD_RUN_ID, RUN_ID]})

    def test_update_run_ids_download_failure_rolls_back(self, tmp_path: Path) -> None:
        """Download failure rolls back the DB PATCH with original run IDs."""
        current_sub = {**SUBMISSION_OUT, "run_ids": [self._OLD_RUN_ID, RUN_ID]}
        updated_sub = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission",
                    return_value=updated_sub,
                ) as mock_patch:
                    with patch(
                        "endpoints_submission_cli.runs.api.download_run_archive",
                        side_effect=APIError("not found"),
                    ):
                        result = _runner.invoke(
                            app,
                            [
                                "submissions",
                                "update",
                                "--submission-id",
                                SUBMISSION_ID,
                                "--run-ids",
                                RUN_ID,
                                *_TOKEN_ARGS,
                            ],
                        )
        assert result.exit_code == 1
        # First call: PATCH forward; second call: rollback with original run IDs
        assert mock_patch.call_count == 2
        mock_patch.assert_any_call(TOKEN, SUBMISSION_ID, {"run_ids": [RUN_ID]})
        mock_patch.assert_any_call(TOKEN, SUBMISSION_ID, {"run_ids": [self._OLD_RUN_ID, RUN_ID]})

    def test_update_run_ids_rejects_additions(self) -> None:
        """§8 no longer provides a post-submission window for adding points.

        The guard fires before anything is fetched or rebuilt, so a mistaken --run-ids
        list cannot leave the submission half-updated.
        """
        current_sub = {**SUBMISSION_OUT, "run_ids": [self._OLD_RUN_ID]}
        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission"
                ) as mock_patch:
                    with patch("endpoints_submission_cli.runs.api.download_run_archive") as mock_dl:
                        result = _runner.invoke(
                            app,
                            [
                                "submissions",
                                "update",
                                "--submission-id",
                                SUBMISSION_ID,
                                "--run-ids",
                                RUN_ID,
                                *_TOKEN_ARGS,
                            ],
                        )
        assert result.exit_code == 1
        assert "Cannot add runs" in result.output
        mock_patch.assert_not_called()
        mock_dl.assert_not_called()

    def test_update_run_ids_allows_pure_removal(self, tmp_path: Path) -> None:
        """Withdrawing a point is still permitted (§8.1), so a shrinking list works."""
        current_sub = {**SUBMISSION_OUT, "run_ids": [self._OLD_RUN_ID, RUN_ID]}
        updated_sub = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        (fake_sub_dir / SUBMISSION_ID).mkdir(exist_ok=True)
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission",
                    return_value=updated_sub,
                ) as mock_patch:
                    with patch(
                        "endpoints_submission_cli.runs.api.download_run_archive",
                        return_value=fake_archive,
                    ):
                        with patch(
                            "endpoints_submission_cli.commands.submissions.update.build_submission_folder",
                            return_value=fake_sub_dir,
                        ):
                            with patch(
                                "endpoints_submission_cli.commands.submissions.update._run_submission_checker"
                            ):
                                with patch(
                                    "endpoints_submission_cli.commands.submissions.update.create_bundle_archive",
                                    return_value=fake_bundle,
                                ):
                                    with patch(
                                        "endpoints_submission_cli.submissions.api.upload_submission_archive"
                                    ):
                                        _run_app(
                                            "submissions",
                                            "update",
                                            "--submission-id",
                                            SUBMISSION_ID,
                                            "--run-ids",
                                            RUN_ID,
                                            *_TOKEN_ARGS,
                                        )
        mock_patch.assert_called_once_with(TOKEN, SUBMISSION_ID, {"run_ids": [RUN_ID]})

    def test_update_run_ids_no_change_applies_date_only(self) -> None:
        """When desired run list equals current, skip rebuild and apply date patch only."""
        current_sub = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}
        updated_sub = {**SUBMISSION_OUT, "target_availability_date": "2026-06-01"}

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.get_submission", return_value=current_sub
            ):
                with patch(
                    "endpoints_submission_cli.submissions.api.update_submission",
                    return_value=updated_sub,
                ) as mock_patch:
                    _run_app(
                        "submissions",
                        "update",
                        "--submission-id",
                        SUBMISSION_ID,
                        "--run-ids",
                        RUN_ID,
                        "--target-availability-date",
                        "2026-06-01",
                        *_TOKEN_ARGS,
                    )
        mock_patch.assert_called_once_with(
            TOKEN, SUBMISSION_ID, {"target_availability_date": "2026-06-01"}
        )

    def test_update_target_availability_date(self) -> None:
        """--target-availability-date only triggers a DB-only PATCH (no rebuild)."""
        updated = {**SUBMISSION_OUT, "target_availability_date": "2026-06-01"}
        with patch(
            "endpoints_submission_cli.submissions.api.update_submission", return_value=updated
        ) as mock_patch:
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                _run_app(
                    "submissions",
                    "update",
                    "--submission-id",
                    SUBMISSION_ID,
                    "--target-availability-date",
                    "2026-06-01",
                    *_TOKEN_ARGS,
                )
        mock_patch.assert_called_once_with(
            TOKEN, SUBMISSION_ID, {"target_availability_date": "2026-06-01"}
        )

    def test_update_no_fields_is_noop(self) -> None:
        with patch("endpoints_submission_cli.submissions.api.update_submission") as mock_patch:
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                _run_app("submissions", "update", "--submission-id", SUBMISSION_ID, *_TOKEN_ARGS)
        mock_patch.assert_not_called()

    def test_update_api_error_exits_1(self) -> None:
        """Date-only PATCH API error exits with code 1."""
        with patch(
            "endpoints_submission_cli.submissions.api.update_submission",
            side_effect=APIError("500"),
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(
                    app,
                    [
                        "submissions",
                        "update",
                        "--submission-id",
                        SUBMISSION_ID,
                        "--target-availability-date",
                        "2026-06-01",
                        *_TOKEN_ARGS,
                    ],
                )
        assert result.exit_code == 1


@pytest.mark.unit
class TestSubmissionPauseLeavesOtherCommands:
    """A pause stops new submissions only; existing ones can still be changed."""

    @pytest.fixture(autouse=True)
    def _paused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pause = _pauses.Pause(
            "end-of-year-2026", datetime.date(2026, 12, 16), datetime.date(2027, 1, 2)
        )
        monkeypatch.setattr(common, "active_pause", lambda: pause)

    def test_update_works_during_pause(self) -> None:
        updated = {**SUBMISSION_OUT, "target_availability_date": "2026-06-01"}
        with patch(
            "endpoints_submission_cli.submissions.api.update_submission", return_value=updated
        ) as mock_patch:
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                _run_app(
                    "submissions",
                    "update",
                    "--submission-id",
                    SUBMISSION_ID,
                    "--target-availability-date",
                    "2026-06-01",
                    *_TOKEN_ARGS,
                )
        mock_patch.assert_called_once()

    def test_withdraw_works_during_pause(self) -> None:
        withdrawn = {**SUBMISSION_OUT, "status": "WITHDRAWN", "pr_number": None}
        with (
            patch(
                "endpoints_submission_cli.submissions.api.withdraw_submission",
                return_value=withdrawn,
            ) as mock_withdraw,
            patch("endpoints_submission_cli.submissions.api.delete_submission_archive"),
            patch("endpoints_submission_cli._http.get_token", return_value=TOKEN),
        ):
            _run_app("submissions", "withdraw", "--submission-id", SUBMISSION_ID, *_TOKEN_ARGS)
        mock_withdraw.assert_called_once()


@pytest.mark.unit
class TestSubmissionsWithdraw:
    def test_withdraw_success(self) -> None:
        withdrawn = {**SUBMISSION_OUT, "status": "WITHDRAWN", "pr_number": _PR_NUMBER}
        with patch(
            "endpoints_submission_cli.submissions.api.withdraw_submission", return_value=withdrawn
        ):
            with patch("endpoints_submission_cli.submissions.api.delete_submission_archive"):
                with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                    _run_app(
                        "submissions",
                        "withdraw",
                        "--submission-id",
                        SUBMISSION_ID,
                        *_TOKEN_ARGS,
                    )

    def test_withdraw_archive_failure_is_warning(self) -> None:
        withdrawn = {**SUBMISSION_OUT, "status": "WITHDRAWN", "pr_number": None}
        with patch(
            "endpoints_submission_cli.submissions.api.withdraw_submission", return_value=withdrawn
        ):
            with patch(
                "endpoints_submission_cli.submissions.api.delete_submission_archive",
                side_effect=APIError("blob error"),
            ):
                with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                    _run_app(
                        "submissions",
                        "withdraw",
                        "--submission-id",
                        SUBMISSION_ID,
                        *_TOKEN_ARGS,
                    )

    def test_withdraw_api_error_exits_1(self) -> None:
        with patch(
            "endpoints_submission_cli.submissions.api.withdraw_submission",
            side_effect=APIError("locked"),
        ):
            with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
                result = _runner.invoke(
                    app,
                    ["submissions", "withdraw", "--submission-id", SUBMISSION_ID, *_TOKEN_ARGS],
                )
        assert result.exit_code == 1


def _make_fake_archive(tmp_path: Path) -> Path:
    """Return a tiny tar.gz for use as a fake downloaded archive."""
    import tarfile

    folder = tmp_path / "fake_run"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "system_info.json").write_text("{}")
    archive = tmp_path / "fake.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(folder, arcname=folder.name)
    return archive


@pytest.mark.unit
class TestSubmissionsCreate:
    def test_create_success(self, tmp_path: Path) -> None:
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive", return_value=fake_archive
            ):
                with patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.create._run_submission_checker"
                    ):
                        with patch(
                            "endpoints_submission_cli.submissions.api.create_submission",
                            return_value=SUBMISSION_OUT,
                        ) as mock_create:
                            with patch(
                                "endpoints_submission_cli.commands.submissions.create.create_bundle_archive",
                                return_value=fake_bundle,
                            ):
                                with patch(
                                    "endpoints_submission_cli.submissions.api.upload_submission_archive"
                                ):
                                    with patch(
                                        "endpoints_submission_cli.submissions.api.update_submission"
                                    ) as mock_update:
                                        _run_app(
                                            "submissions",
                                            "create",
                                            "--division",
                                            "standardized",
                                            "--scenario",
                                            "cop",
                                            "--availability",
                                            "available",
                                            "--run-ids",
                                            RUN_ID,
                                            *_TOKEN_ARGS,
                                        )
        mock_create.assert_called_once()
        # Status is left COMPLIANCE_CHECKING; the lifecycle manager hands it to review.
        mock_update.assert_not_called()
        # Without --test, the submission is created as a non-test entry.
        assert mock_create.call_args.args[1]["is_test"] is False
        # The marker lives inside <submission_id>/, not at the organisation level:
        # the org directory is shared across submissions.
        meta_path = fake_sub_dir / SUBMISSION_ID / "cli_metadata.json"
        assert meta_path.is_file()
        assert not (fake_sub_dir / "cli_metadata.json").exists()
        meta = json.loads(meta_path.read_text())
        assert meta["command"] == "create"
        assert "cli_version" in meta and "created_at" in meta

    def test_shared_tree_flags_reach_the_builder(self, tmp_path: Path) -> None:
        """``--shared-src`` / ``--shared-docs`` are passed through as given, repeatably."""
        import contextlib

        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")
        impl_a = tmp_path / "vllm"
        impl_b = tmp_path / "sglang"
        docs = tmp_path / "shared_docs"
        for d in (impl_a, impl_b, docs):
            d.mkdir()

        with contextlib.ExitStack() as stack:
            patches = [
                patch("endpoints_submission_cli._http.get_token", return_value=TOKEN),
                patch(
                    "endpoints_submission_cli.runs.api.download_run_archive",
                    return_value=fake_archive,
                ),
                patch(
                    "endpoints_submission_cli.commands.submissions.create._run_submission_checker"
                ),
                patch(
                    "endpoints_submission_cli.submissions.api.create_submission",
                    return_value=SUBMISSION_OUT,
                ),
                patch(
                    "endpoints_submission_cli.commands.submissions.create.create_bundle_archive",
                    return_value=fake_bundle,
                ),
                patch("endpoints_submission_cli.submissions.api.upload_submission_archive"),
                patch("endpoints_submission_cli.submissions.api.update_submission"),
            ]
            for pt in patches:
                stack.enter_context(pt)
            mock_build = stack.enter_context(
                patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                )
            )
            _run_app(
                "submissions",
                "create",
                "--division",
                "standardized",
                "--scenario",
                "cop",
                "--availability",
                "available",
                "--run-ids",
                RUN_ID,
                "--shared-src",
                str(impl_a),
                "--shared-src",
                str(impl_b),
                "--shared-docs",
                str(docs),
                *_TOKEN_ARGS,
            )

        kwargs = mock_build.call_args.kwargs
        assert list(kwargs["shared_src_dirs"]) == [impl_a, impl_b]
        assert list(kwargs["shared_docs_dirs"]) == [docs]

    def test_shared_tree_flags_default_to_empty(self, tmp_path: Path) -> None:
        """Omitting them must not change how the builder is called."""
        import contextlib

        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with contextlib.ExitStack() as stack:
            for pt in [
                patch("endpoints_submission_cli._http.get_token", return_value=TOKEN),
                patch(
                    "endpoints_submission_cli.runs.api.download_run_archive",
                    return_value=fake_archive,
                ),
                patch(
                    "endpoints_submission_cli.commands.submissions.create._run_submission_checker"
                ),
                patch(
                    "endpoints_submission_cli.submissions.api.create_submission",
                    return_value=SUBMISSION_OUT,
                ),
                patch(
                    "endpoints_submission_cli.commands.submissions.create.create_bundle_archive",
                    return_value=fake_bundle,
                ),
                patch("endpoints_submission_cli.submissions.api.upload_submission_archive"),
                patch("endpoints_submission_cli.submissions.api.update_submission"),
            ]:
                stack.enter_context(pt)
            mock_build = stack.enter_context(
                patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                )
            )
            _run_app(
                "submissions",
                "create",
                "--division",
                "standardized",
                "--scenario",
                "cop",
                "--availability",
                "available",
                "--run-ids",
                RUN_ID,
                *_TOKEN_ARGS,
            )

        kwargs = mock_build.call_args.kwargs
        assert tuple(kwargs["shared_src_dirs"]) == ()
        assert tuple(kwargs["shared_docs_dirs"]) == ()

    def test_create_test_flag_sets_is_test(self, tmp_path: Path) -> None:
        import contextlib

        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")
        C = "endpoints_submission_cli"

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(f"{C}._http.get_token", return_value=TOKEN))
            stack.enter_context(
                patch(f"{C}.runs.api.download_run_archive", return_value=fake_archive)
            )
            stack.enter_context(
                patch(
                    f"{C}.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                )
            )
            stack.enter_context(patch(f"{C}.commands.submissions.create._run_submission_checker"))
            mock_create = stack.enter_context(
                patch(f"{C}.submissions.api.create_submission", return_value=SUBMISSION_OUT)
            )
            stack.enter_context(
                patch(
                    f"{C}.commands.submissions.create.create_bundle_archive",
                    return_value=fake_bundle,
                )
            )
            stack.enter_context(patch(f"{C}.submissions.api.upload_submission_archive"))
            stack.enter_context(patch(f"{C}.submissions.api.update_submission"))
            _run_app(
                "submissions",
                "create",
                "--division",
                "standardized",
                "--scenario",
                "cop",
                "--availability",
                "available",
                "--run-ids",
                RUN_ID,
                "--test",
                *_TOKEN_ARGS,
            )

        mock_create.assert_called_once()
        assert mock_create.call_args.args[1]["is_test"] is True

    def test_create_download_failure_exits_1(self) -> None:
        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive",
                side_effect=APIError("not found"),
            ):
                result = _runner.invoke(
                    app,
                    [
                        "submissions",
                        "create",
                        "--division",
                        "standardized",
                        "--scenario",
                        "cop",
                        "--availability",
                        "available",
                        "--run-ids",
                        RUN_ID,
                        *_TOKEN_ARGS,
                    ],
                )
        assert result.exit_code == 1

    _CREATE_ARGS = (
        "submissions",
        "create",
        "--division",
        "standardized",
        "--scenario",
        "cop",
        "--availability",
        "available",
        "--run-ids",
        RUN_ID,
        *_TOKEN_ARGS,
    )

    def test_create_outdated_cli_exits_before_downloading(self) -> None:
        """The API rejects an outdated CLI, so don't make the user wait for the checker."""
        with (
            patch(
                "endpoints_submission_cli.commands.submissions.create.outdated",
                return_value=("1.3.2.0", "1.4.0.0"),
            ),
            patch("endpoints_submission_cli.runs.api.download_run_archive") as mock_dl,
            patch("endpoints_submission_cli.submissions.api.create_submission") as mock_create,
        ):
            result = _runner.invoke(app, list(self._CREATE_ARGS))
        assert result.exit_code == 1
        out = _flat(result.output)
        assert "1.3.2.0 is out of date" in out
        assert "requires 1.4.x or later (latest: 1.4.0.0)" in out
        assert "pip install --upgrade endpoints-submission-cli" in out
        mock_dl.assert_not_called()
        mock_create.assert_not_called()

    def test_create_outdated_cli_asks_pypi_not_the_cache(self) -> None:
        with (
            patch(
                "endpoints_submission_cli.commands.submissions.create.outdated", return_value=None
            ) as mock_outdated,
            patch(
                "endpoints_submission_cli.runs.api.download_run_archive",
                side_effect=APIError("not found"),
            ),
        ):
            _runner.invoke(app, list(self._CREATE_ARGS))
        # Fresh from PyPI, and only major.minor counts, as in the API.
        mock_outdated.assert_called_once_with(fresh=True, components=2)

    def test_create_outdated_cli_dry_run_warns_and_continues(self) -> None:
        with (
            patch(
                "endpoints_submission_cli.commands.submissions.create.outdated",
                return_value=("1.3.2.0", "1.4.0.0"),
            ),
            patch(
                "endpoints_submission_cli.runs.api.download_run_archive",
                side_effect=APIError("not found"),
            ) as mock_dl,
        ):
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--dry-run"])
        assert "continuing: this is a dry run" in _flat(result.output)
        mock_dl.assert_called_once()

    @staticmethod
    def _clock(monkeypatch: pytest.MonkeyPatch, now: datetime.datetime) -> None:
        """Evaluate the shipped pause file at *now* instead of the real clock."""
        monkeypatch.setattr(common, "active_pause", lambda: _pauses.active_pause(now))

    def test_create_refused_during_pause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clock(monkeypatch, datetime.datetime(2026, 12, 20, 12, tzinfo=_pauses.PACIFIC))
        with (
            patch("endpoints_submission_cli._http.get_token", return_value=TOKEN) as mock_token,
            patch("endpoints_submission_cli.runs.api.download_run_archive") as mock_dl,
            patch("endpoints_submission_cli.submissions.api.create_submission") as mock_create,
        ):
            result = _runner.invoke(app, list(self._CREATE_ARGS))
        assert result.exit_code == 1
        out = _flat(result.output)
        assert "Submissions are paused (end-of-year-2026: 2026-12-16 through 2027-01-02" in out
        assert "New submissions open again on 2027-01-03" in out
        assert "--dry-run, submissions update, remove-run and withdraw still work" in out
        assert "dry run" not in out.replace("--dry-run", "")
        # Refused before anything else: no token lookup, no download, no API call.
        mock_token.assert_not_called()
        mock_dl.assert_not_called()
        mock_create.assert_not_called()

    def test_create_refused_during_pause_before_other_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pause wins over a bad --embargo-date: there is nothing to fix today."""
        self._clock(monkeypatch, datetime.datetime(2027, 1, 2, 23, 59, tzinfo=_pauses.PACIFIC))
        result = _runner.invoke(app, [*self._CREATE_ARGS, "--embargo-date", "not-a-date"])
        assert result.exit_code == 1
        out = _flat(result.output)
        assert "Submissions are paused" in out
        assert "Invalid --embargo-date" not in out

    def test_create_dry_run_during_pause_warns_and_continues(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clock(monkeypatch, datetime.datetime(2026, 12, 16, 8, tzinfo=datetime.timezone.utc))
        with (
            patch(
                "endpoints_submission_cli.runs.api.download_run_archive",
                side_effect=APIError("not found"),
            ) as mock_dl,
            patch("endpoints_submission_cli.submissions.api.create_submission") as mock_create,
        ):
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--dry-run"])
        out = _flat(result.output)
        assert "Submissions are paused" in out
        assert "A real submission would be refused now; continuing because this is a dry run" in out
        mock_dl.assert_called_once()
        mock_create.assert_not_called()

    @pytest.mark.parametrize(
        "now",
        [
            # The last minute before the pause: Dec 15 is open until end of day, Pacific.
            datetime.datetime(2026, 12, 15, 23, 59, tzinfo=_pauses.PACIFIC),
            datetime.datetime(2027, 1, 3, tzinfo=_pauses.PACIFIC),
        ],
    )
    def test_create_outside_pause_unaffected(
        self, monkeypatch: pytest.MonkeyPatch, now: datetime.datetime
    ) -> None:
        self._clock(monkeypatch, now)
        with patch(
            "endpoints_submission_cli.runs.api.download_run_archive",
            side_effect=APIError("not found"),
        ) as mock_dl:
            result = _runner.invoke(app, list(self._CREATE_ARGS))
        assert "paused" not in _flat(result.output)
        mock_dl.assert_called_once()

    def test_create_checker_failure_exits_1(self, tmp_path: Path) -> None:

        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive", return_value=fake_archive
            ):
                with patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.create._run_submission_checker",
                        side_effect=SubmissionCheckError("1 error"),
                    ):
                        result = _runner.invoke(
                            app,
                            [
                                "submissions",
                                "create",
                                "--division",
                                "standardized",
                                "--scenario",
                                "cop",
                                "--availability",
                                "available",
                                "--run-ids",
                                RUN_ID,
                                *_TOKEN_ARGS,
                            ],
                        )
        assert result.exit_code == 1

    def test_create_checker_failure_explains_missing_system_power(self, tmp_path: Path) -> None:
        """The bundle is built from the run archives; say so when the descriptor is absent."""
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        (fake_sub_dir / PENDING_SUBMISSION_ID / "results" / "HPE_sys").mkdir(parents=True)

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive", return_value=fake_archive
            ):
                with patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.create._run_submission_checker",
                        side_effect=SubmissionCheckError("Missing system_power.json"),
                    ):
                        result = _runner.invoke(
                            app,
                            [
                                "submissions",
                                "create",
                                "--division",
                                "standardized",
                                "--scenario",
                                "cop",
                                "--availability",
                                "available",
                                "--run-ids",
                                RUN_ID,
                                *_TOKEN_ARGS,
                            ],
                        )
        assert result.exit_code == 1
        assert "HPE_sys" in result.output
        assert "--system-power" in result.output

    def test_create_api_error_exits_1(self, tmp_path: Path) -> None:
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive", return_value=fake_archive
            ):
                with patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.create._run_submission_checker"
                    ):
                        with patch(
                            "endpoints_submission_cli.submissions.api.create_submission",
                            side_effect=APIError("500"),
                        ):
                            result = _runner.invoke(
                                app,
                                [
                                    "submissions",
                                    "create",
                                    "--division",
                                    "standardized",
                                    "--scenario",
                                    "cop",
                                    "--availability",
                                    "available",
                                    "--run-ids",
                                    RUN_ID,
                                    *_TOKEN_ARGS,
                                ],
                            )
        assert result.exit_code == 1

    def test_create_upload_failure_rolls_back(self, tmp_path: Path) -> None:
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.runs.api.download_run_archive", return_value=fake_archive
            ):
                with patch(
                    "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
                    return_value=fake_sub_dir,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.create._run_submission_checker"
                    ):
                        with patch(
                            "endpoints_submission_cli.submissions.api.create_submission",
                            return_value=SUBMISSION_OUT,
                        ):
                            with patch(
                                "endpoints_submission_cli.commands.submissions.create.create_bundle_archive",
                                return_value=fake_bundle,
                            ):
                                with patch(
                                    "endpoints_submission_cli.submissions.api.upload_submission_archive",
                                    side_effect=APIError("upload failed"),
                                ):
                                    with patch(
                                        "endpoints_submission_cli.submissions.api.withdraw_submission"
                                    ) as mock_withdraw:
                                        result = _runner.invoke(
                                            app,
                                            [
                                                "submissions",
                                                "create",
                                                "--division",
                                                "standardized",
                                                "--scenario",
                                                "cop",
                                                "--availability",
                                                "available",
                                                "--run-ids",
                                                RUN_ID,
                                                *_TOKEN_ARGS,
                                            ],
                                        )
        assert result.exit_code == 1
        mock_withdraw.assert_called_once_with(TOKEN, SUBMISSION_ID)


@pytest.mark.unit
class TestSubmissionsRemoveRun:
    _REMOVED_RUN_ID = "cccccccc-cccc-cccc-cccc-cccccccccccc"

    def test_remove_run_success(self, tmp_path: Path) -> None:
        sub_out = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}
        fake_archive = _make_fake_archive(tmp_path)
        fake_sub_dir = tmp_path / "sub"
        fake_sub_dir.mkdir()
        # build_submission_folder returns the org dir; the submission level lives below it.
        (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir()
        # These commands pass submission_id to the builder, so the rebuilt tree
        # carries the real id rather than the placeholder.
        (fake_sub_dir / SUBMISSION_ID).mkdir(exist_ok=True)
        fake_bundle = tmp_path / "bundle.tar.gz"
        fake_bundle.write_bytes(b"bundle")

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.remove_run_from_submission",
                return_value=sub_out,
            ):
                with patch(
                    "endpoints_submission_cli.runs.api.download_run_archive",
                    return_value=fake_archive,
                ):
                    with patch(
                        "endpoints_submission_cli.commands.submissions.remove_run.build_submission_folder",
                        return_value=fake_sub_dir,
                    ):
                        with patch(
                            "endpoints_submission_cli.commands.submissions.remove_run._run_submission_checker"
                        ):
                            with patch(
                                "endpoints_submission_cli.commands.submissions.remove_run.create_bundle_archive",
                                return_value=fake_bundle,
                            ):
                                with patch(
                                    "endpoints_submission_cli.submissions.api.upload_submission_archive"
                                ):
                                    _run_app(
                                        "submissions",
                                        "remove-run",
                                        "--submission-id",
                                        SUBMISSION_ID,
                                        "--run-id",
                                        self._REMOVED_RUN_ID,
                                        *_TOKEN_ARGS,
                                    )

    def test_remove_run_no_runs_left(self) -> None:
        sub_out = {**SUBMISSION_OUT, "run_ids": []}

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.remove_run_from_submission",
                return_value=sub_out,
            ):
                _run_app(
                    "submissions",
                    "remove-run",
                    "--submission-id",
                    SUBMISSION_ID,
                    "--run-id",
                    self._REMOVED_RUN_ID,
                    *_TOKEN_ARGS,
                )

    def test_remove_run_api_error_exits_1(self) -> None:
        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.remove_run_from_submission",
                side_effect=APIError("not found"),
            ):
                result = _runner.invoke(
                    app,
                    [
                        "submissions",
                        "remove-run",
                        "--submission-id",
                        SUBMISSION_ID,
                        "--run-id",
                        self._REMOVED_RUN_ID,
                        *_TOKEN_ARGS,
                    ],
                )
        assert result.exit_code == 1

    def test_remove_run_download_failure_rolls_back(self, tmp_path: Path) -> None:
        sub_out = {**SUBMISSION_OUT, "run_ids": [RUN_ID]}

        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.remove_run_from_submission",
                return_value=sub_out,
            ):
                with patch(
                    "endpoints_submission_cli.runs.api.download_run_archive",
                    side_effect=APIError("not found"),
                ):
                    with patch(
                        "endpoints_submission_cli.submissions.api.add_run_to_submission"
                    ) as mock_rollback:
                        result = _runner.invoke(
                            app,
                            [
                                "submissions",
                                "remove-run",
                                "--submission-id",
                                SUBMISSION_ID,
                                "--run-id",
                                self._REMOVED_RUN_ID,
                                *_TOKEN_ARGS,
                            ],
                        )
        assert result.exit_code == 1
        mock_rollback.assert_called_once_with(TOKEN, SUBMISSION_ID, self._REMOVED_RUN_ID)


_PROMPT_TEXT = "Would you like to continue?"
_WARNING_TEXT = "publicly viewable on the visualizer"


@contextlib.contextmanager
def _patched_create(tmp_path: Path):
    """Patch out every side effect of `submissions create` past the confirmation prompt."""
    fake_sub_dir = tmp_path / "sub"
    fake_sub_dir.mkdir(exist_ok=True)
    # build_submission_folder returns the org dir; the submission level lives below it.
    (fake_sub_dir / PENDING_SUBMISSION_ID).mkdir(exist_ok=True)
    fake_bundle = tmp_path / "bundle.tar.gz"
    fake_bundle.write_bytes(b"bundle")
    targets = [
        patch("endpoints_submission_cli._http.get_token", return_value=TOKEN),
        patch(
            "endpoints_submission_cli.runs.api.download_run_archive",
            return_value=_make_fake_archive(tmp_path),
        ),
        patch(
            "endpoints_submission_cli.commands.submissions.create.build_submission_folder",
            return_value=fake_sub_dir,
        ),
        patch("endpoints_submission_cli.commands.submissions.create._run_submission_checker"),
        patch(
            "endpoints_submission_cli.commands.submissions.create.create_bundle_archive",
            return_value=fake_bundle,
        ),
        patch("endpoints_submission_cli.submissions.api.upload_submission_archive"),
        patch("endpoints_submission_cli.submissions.api.update_submission"),
    ]
    with contextlib.ExitStack() as stack:
        for target in targets:
            stack.enter_context(target)
        yield stack.enter_context(
            patch(
                "endpoints_submission_cli.submissions.api.create_submission",
                return_value=SUBMISSION_OUT,
            )
        )


@pytest.mark.unit
class TestProvisionalConfirmation:
    """`--provisional` must be confirmed before anything is submitted."""

    _CREATE_ARGS = [
        "submissions",
        "create",
        "--division",
        "standardized",
        "--scenario",
        "cop",
        "--availability",
        "available",
        "--run-ids",
        RUN_ID,
        *_TOKEN_ARGS,
    ]

    def test_no_prompt_without_provisional(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, self._CREATE_ARGS)
        assert result.exit_code == 0, result.output
        assert _PROMPT_TEXT not in result.output
        assert mock_create.call_args[0][1]["early_publish"] is False

    def test_declining_prompt_exits_1_without_downloading(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--provisional"], input="n\n")
        assert result.exit_code == 1
        assert _WARNING_TEXT in result.output
        assert "peer review pending" in result.output
        mock_create.assert_not_called()

    def test_accepting_prompt_sets_flag(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--provisional"], input="y\n")
        assert result.exit_code == 0, result.output
        assert _PROMPT_TEXT in result.output
        assert mock_create.call_args[0][1]["early_publish"] is True

    def test_empty_answer_declines(self, tmp_path: Path) -> None:
        """The prompt defaults to "no" — a bare Enter must not publish."""
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--provisional"], input="\n")
        assert result.exit_code == 1
        mock_create.assert_not_called()

    def test_yes_flag_skips_prompt(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--provisional", "--yes"])
        assert result.exit_code == 0, result.output
        assert _PROMPT_TEXT not in result.output
        assert _WARNING_TEXT in result.output
        assert mock_create.call_args[0][1]["early_publish"] is True

    def test_dry_run_skips_prompt(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--provisional", "--dry-run"])
        assert result.exit_code == 0, result.output
        assert _PROMPT_TEXT not in result.output
        mock_create.assert_not_called()

    def test_embargo_without_provisional_is_confidential(self, tmp_path: Path) -> None:
        """Rules §6.2 mode B: an embargo alone neither prompts nor requests early publication."""
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(
                app, [*self._CREATE_ARGS, "--embargo-date", "2099-01-06T16:00:00Z"]
            )
        assert result.exit_code == 0, result.output
        assert _PROMPT_TEXT not in result.output
        payload = mock_create.call_args[0][1]
        assert payload["early_publish"] is False
        assert payload["embargo_date"] == "2099-01-06T16:00:00Z"


@pytest.mark.unit
class TestEmbargoDateTimeZone:
    """--embargo-date must carry a time zone; a bare time is rejected, never guessed."""

    _CREATE_ARGS = TestProvisionalConfirmation._CREATE_ARGS

    @pytest.mark.parametrize("value", ["2099-01-06T16:00:00Z", "2099-01-06T08:00:00-08:00"])
    def test_value_with_time_zone_is_sent_unchanged(self, tmp_path: Path, value: str) -> None:
        with _patched_create(tmp_path) as mock_create:
            result = _runner.invoke(app, [*self._CREATE_ARGS, "--embargo-date", value])
        assert result.exit_code == 0, result.output
        assert mock_create.call_args[0][1]["embargo_date"] == value

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("2099-01-06T16:00:00", "has no time zone"),
            ("next tuesday", "Invalid --embargo-date"),
            ("2020-01-01T00:00:00Z", "not in the future"),
        ],
        ids=["bare-time", "unparseable", "past"],
    )
    def test_bad_value_exits_before_downloading(
        self, tmp_path: Path, value: str, message: str
    ) -> None:
        with _patched_create(tmp_path) as mock_create:
            with patch("endpoints_submission_cli.runs.api.download_run_archive") as mock_download:
                result = _runner.invoke(app, [*self._CREATE_ARGS, "--embargo-date", value])
        assert result.exit_code == 1
        assert message in _flat(result.output)
        mock_download.assert_not_called()
        mock_create.assert_not_called()

    def test_bare_time_message_suggests_offsets(self, tmp_path: Path) -> None:
        with _patched_create(tmp_path):
            result = _runner.invoke(
                app, [*self._CREATE_ARGS, "--embargo-date", "2099-01-06T16:00:00"]
            )
        output = _flat(result.output)
        assert "2099-01-06T16:00:00Z (UTC)" in output
        assert "2099-01-06T16:00:00-08:00 (Pacific)" in output

    def test_update_allows_a_past_date(self) -> None:
        """Moving the embargo up, even into the past, is how a submitter lifts it."""
        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch(
                "endpoints_submission_cli.submissions.api.update_submission",
                return_value=SUBMISSION_OUT,
            ) as mock_patch:
                _run_app(
                    "submissions",
                    "update",
                    "--submission-id",
                    SUBMISSION_ID,
                    "--embargo-date",
                    "2020-01-01T00:00:00Z",
                    *_TOKEN_ARGS,
                )
        assert mock_patch.call_args[0][2] == {"embargo_date": "2020-01-01T00:00:00Z"}

    @pytest.mark.parametrize("value", ["2099-01-06T16:00:00", "soon"])
    def test_update_rejects_bad_value_before_patching(self, value: str) -> None:
        with patch("endpoints_submission_cli._http.get_token", return_value=TOKEN):
            with patch("endpoints_submission_cli.submissions.api.update_submission") as mock_patch:
                result = _runner.invoke(
                    app,
                    [
                        "submissions",
                        "update",
                        "--submission-id",
                        SUBMISSION_ID,
                        "--embargo-date",
                        value,
                        *_TOKEN_ARGS,
                    ],
                )
        assert result.exit_code == 1
        mock_patch.assert_not_called()


class TestNoPublicationCycleFlag:
    """Nobody picks a cycle at submit time any more; the lifecycle manager
    publishes from the finalization time and records the cycle it used."""

    @pytest.mark.parametrize(
        "args",
        [
            ["submissions", "create", "--publication-cycle", "2026-11-C0"],
            [
                "submissions",
                "update",
                "--submission-id",
                "x",
                "--publication-cycle",
                "2026-11-C0",
            ],
        ],
    )
    def test_flag_is_rejected(self, args: list[str]) -> None:
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2
        assert "No such option: --publication-cycle" in result.output


@pytest.mark.unit
class TestCreateLocalRemoved:
    """`submissions create-local` was deprecated in 1.1 and is gone."""

    def test_command_no_longer_exists(self) -> None:
        result = CliRunner().invoke(app, ["submissions", "create-local", "--help"])
        assert result.exit_code == 2
        assert "No such command 'create-local'" in result.output

    def test_not_listed_in_help(self) -> None:
        result = CliRunner().invoke(app, ["submissions", "--help"])
        assert result.exit_code == 0
        assert "create-local" not in result.output
