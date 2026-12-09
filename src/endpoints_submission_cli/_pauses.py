# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Scheduled submission pauses (Submission Rules, "Scheduled pauses").

During a pause no new submissions are accepted: ``submissions create`` refuses to run,
while ``--dry-run``, ``update``, ``remove-run`` and ``withdraw`` keep working.

The pauses ship as data (``data/pauses.yaml``) so next year's break is one new entry.
Unlike the checker's seed sets there is deliberately no environment-variable override:
a submitter must not be able to switch a pause off.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

__all__ = ["PACIFIC", "Pause", "PauseConfigError", "active_pause", "load_pauses"]

#: Pause dates are Pacific calendar dates, like the rest of the publication schedule.
PACIFIC = ZoneInfo("America/Los_Angeles")

_PAUSES_FILE = Path(__file__).parent / "data" / "pauses.yaml"


class PauseConfigError(ValueError):
    """Raised when the pause file cannot be read or is malformed."""


@dataclass(frozen=True)
class Pause:
    """One scheduled pause.

    Attributes:
        name: The pause's identifier, e.g. ``"end-of-year-2026"``.
        start: First Pacific calendar date of the pause (inclusive).
        end: Last Pacific calendar date of the pause (inclusive).
    """

    name: str
    start: datetime.date
    end: datetime.date

    @property
    def resumes(self) -> datetime.date:
        """The Pacific date on which new submissions are accepted again."""
        return self.end + datetime.timedelta(days=1)

    def contains(self, day: datetime.date) -> bool:
        """Whether the Pacific calendar date *day* falls within the pause."""
        return self.start <= day <= self.end


def load_pauses() -> tuple[Pause, ...]:
    """Load the scheduled pauses shipped with the CLI.

    Returns:
        Every pause, in file order. An empty ``pauses`` list is valid: no pause.

    Raises:
        PauseConfigError: If the file is missing, unreadable, not valid YAML, or does
            not carry a well-formed ``pauses`` list.
    """
    path = _PAUSES_FILE
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PauseConfigError(f"Cannot read pause file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise PauseConfigError(f"Invalid YAML in pause file {path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("pauses"), list):
        raise PauseConfigError(f"{path} must define a top-level 'pauses' list")

    pauses: list[Pause] = []
    for index, entry in enumerate(raw["pauses"]):
        if not isinstance(entry, dict):
            raise PauseConfigError(f"{path}: pauses[{index}] is not a mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise PauseConfigError(f"{path}: pauses[{index}] has no 'name'")
        start = _date(path, name, "start", entry.get("start"))
        end = _date(path, name, "end", entry.get("end"))
        if start > end:
            raise PauseConfigError(f"{path}: pause {name!r} starts ({start}) after it ends ({end})")
        pauses.append(Pause(name=name, start=start, end=end))
    return tuple(pauses)


def active_pause(now: datetime.datetime | None = None) -> Pause | None:
    """The pause in force at *now*, if any.

    Args:
        now: A time-zone-aware instant; defaults to the current time. It is converted
            to a Pacific calendar date before comparing.

    Returns:
        The first pause containing that Pacific date, or ``None``.

    Raises:
        ValueError: If *now* has no time zone.
        PauseConfigError: If the pause file is malformed.
    """
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("active_pause needs a time-zone-aware datetime")
    today = now.astimezone(PACIFIC).date()
    for pause in load_pauses():
        if pause.contains(today):
            return pause
    return None


def _date(path: Path, name: str, key: str, value: object) -> datetime.date:
    """Read a ``YYYY-MM-DD`` value, whether YAML already parsed it or left a string."""
    # YAML turns a bare 2026-12-15 into a date; a time as well would be a datetime,
    # which is a date subclass but not a calendar date.
    if isinstance(value, datetime.datetime):
        raise PauseConfigError(f"{path}: pause {name!r} '{key}' must be a date, not a date-time")
    if isinstance(value, datetime.date):
        return value
    if isinstance(value, str):
        try:
            return datetime.date.fromisoformat(value)
        except ValueError:
            pass
    raise PauseConfigError(f"{path}: pause {name!r} '{key}' must be a YYYY-MM-DD date")
