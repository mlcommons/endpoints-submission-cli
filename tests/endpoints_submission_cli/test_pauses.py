# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scheduled submission pauses."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from endpoints_submission_cli import _pauses
from endpoints_submission_cli._pauses import PACIFIC, Pause, PauseConfigError

_UTC = datetime.timezone.utc


def _pacific(*args: int) -> datetime.datetime:
    return datetime.datetime(*args, tzinfo=PACIFIC)


@pytest.fixture
def pause_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A replacement pause file the loader reads instead of the shipped one."""
    path = tmp_path / "pauses.yaml"
    monkeypatch.setattr(_pauses, "_PAUSES_FILE", path)
    return path


@pytest.mark.unit
class TestShippedFile:
    def test_loads_end_of_year_2026(self) -> None:
        pauses = _pauses.load_pauses()
        assert (
            Pause("end-of-year-2026", datetime.date(2026, 12, 16), datetime.date(2027, 1, 2))
            in pauses
        )

    def test_every_pause_is_well_formed(self) -> None:
        for pause in _pauses.load_pauses():
            assert pause.start <= pause.end

    def test_resumes_the_day_after_the_end(self) -> None:
        pause = Pause("p", datetime.date(2026, 12, 15), datetime.date(2027, 1, 2))
        assert pause.resumes == datetime.date(2027, 1, 3)


@pytest.mark.unit
class TestActivePause:
    @pytest.mark.parametrize(
        ("now", "active"),
        [
            # Submissions stay open through the end of Dec 15, Pacific.
            (_pacific(2026, 12, 15, 0, 0), False),
            (_pacific(2026, 12, 15, 23, 59), False),
            (_pacific(2026, 12, 16, 0, 0), True),
            (_pacific(2026, 12, 25, 12, 0), True),
            (_pacific(2027, 1, 2, 23, 59), True),
            (_pacific(2027, 1, 3, 0, 0), False),
            # 07:59 UTC is still 23:59 on Dec 15 in Los Angeles (PST, UTC-8).
            (datetime.datetime(2026, 12, 16, 7, 59, tzinfo=_UTC), False),
            (datetime.datetime(2026, 12, 16, 8, 0, tzinfo=_UTC), True),
            # Jan 3 08:00 UTC is midnight Pacific: open again.
            (datetime.datetime(2027, 1, 3, 7, 59, tzinfo=_UTC), True),
            (datetime.datetime(2027, 1, 3, 8, 0, tzinfo=_UTC), False),
        ],
    )
    def test_boundaries(self, now: datetime.datetime, active: bool) -> None:
        pause = _pauses.active_pause(now)
        if active:
            assert pause is not None
            assert pause.name == "end-of-year-2026"
        else:
            assert pause is None

    def test_defaults_to_the_current_time(self) -> None:
        today = datetime.datetime.now(PACIFIC).date()
        expected = next((p for p in _pauses.load_pauses() if p.contains(today)), None)
        assert _pauses.active_pause() == expected

    def test_naive_datetime_rejected(self) -> None:
        with pytest.raises(ValueError, match="time-zone-aware"):
            _pauses.active_pause(datetime.datetime(2026, 12, 20))

    def test_empty_list_means_no_pause(self, pause_file: Path) -> None:
        pause_file.write_text("pauses: []\n", encoding="utf-8")
        assert _pauses.active_pause(_pacific(2026, 12, 20, 12, 0)) is None

    def test_next_years_pause_is_one_entry(self, pause_file: Path) -> None:
        pause_file.write_text(
            "pauses:\n"
            "  - name: end-of-year-2026\n    start: 2026-12-15\n    end: 2027-01-02\n"
            "  - name: end-of-year-2027\n    start: '2027-12-14'\n    end: '2028-01-01'\n",
            encoding="utf-8",
        )
        pause = _pauses.active_pause(_pacific(2027, 12, 31, 9, 0))
        assert pause is not None
        assert pause.name == "end-of-year-2027"
        assert pause.resumes == datetime.date(2028, 1, 2)

    def test_publication_stop_does_not_move_the_submission_pause(self, pause_file: Path) -> None:
        # publication_stop is the lifecycle manager's; submissions stop from start.
        pause_file.write_text(
            "pauses:\n  - name: p\n    start: 2026-12-15\n    end: 2027-01-02\n"
            "    publication_stop: 2026-12-17\n",
            encoding="utf-8",
        )
        assert _pauses.active_pause(_pacific(2026, 12, 15, 0, 0)) is not None


@pytest.mark.unit
class TestMalformedFile:
    @pytest.mark.parametrize(
        ("content", "match"),
        [
            ("pauses: [\n", "Invalid YAML"),
            ("- just a list\n", "top-level 'pauses' list"),
            ("pauses: nope\n", "top-level 'pauses' list"),
            ("pauses:\n  - not a mapping\n", r"pauses\[0\] is not a mapping"),
            ("pauses:\n  - start: 2026-12-15\n    end: 2027-01-02\n", r"pauses\[0\] has no 'name'"),
            ("pauses:\n  - name: p\n    end: 2027-01-02\n", "'start' must be a YYYY-MM-DD date"),
            (
                "pauses:\n  - name: p\n    start: 2026-12-15\n    end: soon\n",
                "'end' must be a YYYY-MM-DD date",
            ),
            (
                "pauses:\n  - name: p\n    start: 2026-12-15 08:00:00\n    end: 2027-01-02\n",
                "must be a date, not a date-time",
            ),
            (
                "pauses:\n  - name: p\n    start: 2027-01-03\n    end: 2027-01-02\n",
                "starts \\(2027-01-03\\) after it ends \\(2027-01-02\\)",
            ),
        ],
    )
    def test_raises_clear_error(self, pause_file: Path, content: str, match: str) -> None:
        pause_file.write_text(content, encoding="utf-8")
        with pytest.raises(PauseConfigError, match=match):
            _pauses.load_pauses()

    def test_missing_file(self, pause_file: Path) -> None:
        with pytest.raises(PauseConfigError, match="Cannot read pause file"):
            _pauses.load_pauses()

    def test_single_day_pause_is_valid(self, pause_file: Path) -> None:
        pause_file.write_text(
            "pauses:\n  - name: p\n    start: 2026-12-15\n    end: 2026-12-15\n", encoding="utf-8"
        )
        assert _pauses.load_pauses() == (
            Pause("p", datetime.date(2026, 12, 15), datetime.date(2026, 12, 15)),
        )
