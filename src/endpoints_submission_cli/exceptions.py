# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Custom exceptions for endpoints-submission-cli."""

__all__ = [
    "APIError",
    "AuthError",
    "ArchiveError",
    "RunFolderError",
    "SubmissionBuildError",
    "SubmissionCheckError",
]


class APIError(Exception):
    """Raised when a Submission API call fails.

    ``status_code`` is the HTTP status when the API answered, ``None`` when the
    request never got a response. ``detail`` is the reason the API gave, when it
    gave one: it is ``None`` when the response carried no reason of its own (a
    non-JSON body, or a ``detail`` that only repeats the status, such as
    "Service Unavailable").
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, detail: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class AuthError(APIError):
    """Raised when the API key is missing or rejected."""


class ArchiveError(Exception):
    """Raised when archive upload, download, or extraction fails."""


class RunFolderError(Exception):
    """Raised when the run folder is missing required files or has invalid content."""


class SubmissionBuildError(Exception):
    """Raised when assembling the submission folder structure fails."""


class SubmissionCheckError(Exception):
    """Raised when the Submission Checker reports validation errors."""


class TruncationError(Exception):
    """Raised when a results payload's ``responses`` cannot be truncated under the cap.

    Guards against silently shipping an un-truncated (potentially multi-GB) payload
    when ``responses`` is an unexpected shape the truncator does not handle.
    """
