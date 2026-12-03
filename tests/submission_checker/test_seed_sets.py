# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Tests for the published seed-set registry (§4.6 Seed Rotation)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from submission_checker.seed_sets import (
    SEED_SETS_ENV_VAR,
    SeedSetError,
    bundled_seed_sets_path,
    load_seed_sets,
)

#: The values published in `mlcommons/endpoints_policies` PR #117's seedset.yaml.
#: Asserted literally: these are the seeds every v1.0 submission is checked against,
#: so a typo here would silently reject every compliant bundle.
_PR117_SET_A = {
    "scheduler_rng_seed": 10487924139932647040,
    "sample_index_rng_seed": 586478644936801402,
    "model_seed": 9315206023656308754,
}

#: Set B, published for cohort 2026-11-C0 in `endpoints_policies` PR #155.
_PR155_SET_B = {
    "scheduler_rng_seed": 17312635550606430962,
    "sample_index_rng_seed": 6679150691998295617,
    "model_seed": 2538075066783666738,
}

#: Set C, published for cohort 2026-12-C0 in `endpoints_policies` PR #172.
_PR172_SET_C = {
    "scheduler_rng_seed": 15102648704164468186,
    "sample_index_rng_seed": 5702721951642215692,
    "model_seed": 2000445130449863912,
}


def _write_registry(path: Path, entries: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"seed_sets": entries}))
    return path


class TestBundledRegistry:
    def test_mirrors_pr117(self) -> None:
        seed_set = load_seed_sets()["A"]
        assert seed_set.seeds == _PR117_SET_A

    def test_mirrors_pr155(self) -> None:
        seed_set = load_seed_sets()["B"]
        assert seed_set.seeds == _PR155_SET_B

    def test_mirrors_pr172(self) -> None:
        seed_set = load_seed_sets()["C"]
        assert seed_set.seeds == _PR172_SET_C

    def test_carries_exactly_the_published_sets(self) -> None:
        """Sets are never removed upstream, so A and B stay alongside the newer C."""
        assert set(load_seed_sets()) == {"A", "B", "C"}

    def test_seeds_are_not_the_v07_constant(self) -> None:
        """v0.7 fixed every seed at 42; v1.0 rotates them, which is why the rule changed."""
        for seed_set in load_seed_sets().values():
            assert all(value != 42 for value in seed_set.seeds.values())

    def test_each_set_keeps_its_own_adoption_window(self) -> None:
        """§4.6: adoptable for the publication cohort and the three following it.

        The bundled registry is keyed by cohort, so each set's window is the list of
        cohorts that carry it; older sets stay listed until their window ends.
        """
        sets = load_seed_sets()
        assert sets["A"].cohorts == (
            "2026-10-C1",
            "2026-11-C0",
            "2026-11-C1",
            "2026-12-C0",
        )
        assert sets["B"].cohorts == (
            "2026-11-C0",
            "2026-11-C1",
            "2026-12-C0",
            "2026-12-C1",
        )
        assert sets["C"].cohorts == ("2026-12-C0", "2026-12-C1", "2027-01-C0", "2027-01-C1")

    def test_bundled_file_is_cohort_keyed(self) -> None:
        raw = yaml.safe_load(bundled_seed_sets_path().read_text(encoding="utf-8"))
        assert isinstance(raw["cohorts"], dict)
        assert raw["version"] == 2.0

    def test_bundled_v2_matches_its_v1_equivalent(self, tmp_path: Path) -> None:
        """Spec §5.5: the cohort-keyed file and its set-first form load identically."""
        windows = {
            "A": ["2026-10-C1", "2026-11-C0", "2026-11-C1", "2026-12-C0"],
            "B": ["2026-11-C0", "2026-11-C1", "2026-12-C0", "2026-12-C1"],
            "C": ["2026-12-C0", "2026-12-C1", "2027-01-C0", "2027-01-C1"],
        }
        seeds = {"A": _PR117_SET_A, "B": _PR155_SET_B, "C": _PR172_SET_C}
        v1_path = tmp_path / "v1.yaml"
        v1_path.write_text(
            yaml.safe_dump(
                {
                    "cohort": {
                        "version": 1.0,
                        "cohort-id": "2026-12-C0",
                        "seed_sets": [
                            {"id": set_id, **seeds[set_id], "cohorts": windows[set_id]}
                            for set_id in windows
                        ],
                    }
                }
            )
        )
        assert load_seed_sets(v1_path) == load_seed_sets()

    def test_bundled_file_ships_with_the_package(self) -> None:
        assert bundled_seed_sets_path().is_file()


class TestRegistryShapes:
    """The older set-first shapes (nested under `cohort:`, or flat) are still read."""

    def test_upstream_cohort_shape(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "cohort": {
                        "version": 1.0,
                        "cohort-id": "2027-03-C0",
                        "seed_sets": [
                            {
                                "id": "Z",
                                "scheduler_rng_seed": 1,
                                "sample_index_rng_seed": 2,
                                "model_seed": 3,
                            }
                        ],
                    }
                }
            )
        )
        z = load_seed_sets(path)["Z"]
        assert z.cohorts == ("2027-03-C0", "2027-03-C1", "2027-04-C0", "2027-04-C1")

    def test_flat_shape_still_parses_but_declares_no_window(self, tmp_path: Path) -> None:
        """A file predating the cohort wrapper leaves the adoption test unevaluable."""
        path = tmp_path / "seeds.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "seed_sets": [
                        {
                            "id": "Z",
                            "scheduler_rng_seed": 1,
                            "sample_index_rng_seed": 2,
                            "model_seed": 3,
                        }
                    ]
                }
            )
        )
        assert load_seed_sets(path)["Z"].cohorts == ()

    def test_per_set_cohorts_override_the_derived_window(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "cohort": {
                        "cohort-id": "2026-10-C1",
                        "seed_sets": [
                            {
                                "id": "Z",
                                "scheduler_rng_seed": 1,
                                "sample_index_rng_seed": 2,
                                "model_seed": 3,
                                "cohorts": ["2030-01-C0"],
                            }
                        ],
                    }
                }
            )
        )
        assert load_seed_sets(path)["Z"].cohorts == ("2030-01-C0",)


class TestOverrides:
    def test_explicit_path_wins(self, tmp_path: Path) -> None:
        path = _write_registry(
            tmp_path / "seeds.yaml",
            [{"id": "Z", "scheduler_rng_seed": 1, "sample_index_rng_seed": 2, "model_seed": 3}],
        )
        sets = load_seed_sets(path)
        assert list(sets) == ["Z"]
        assert sets["Z"].seeds == {
            "scheduler_rng_seed": 1,
            "sample_index_rng_seed": 2,
            "model_seed": 3,
        }

    def test_environment_variable_is_honoured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write_registry(
            tmp_path / "seeds.yaml",
            [{"id": "E", "scheduler_rng_seed": 1, "sample_index_rng_seed": 2, "model_seed": 3}],
        )
        monkeypatch.setenv(SEED_SETS_ENV_VAR, str(path))
        assert list(load_seed_sets()) == ["E"]

    def test_explicit_path_beats_the_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_path = _write_registry(
            tmp_path / "env.yaml",
            [{"id": "E", "scheduler_rng_seed": 1, "sample_index_rng_seed": 2, "model_seed": 3}],
        )
        arg_path = _write_registry(
            tmp_path / "arg.yaml",
            [{"id": "A", "scheduler_rng_seed": 4, "sample_index_rng_seed": 5, "model_seed": 6}],
        )
        monkeypatch.setenv(SEED_SETS_ENV_VAR, str(env_path))
        assert list(load_seed_sets(arg_path)) == ["A"]

    def test_cohorts_are_read_when_present(self, tmp_path: Path) -> None:
        """Forward-compatibility: the loader already reads the key §4.6 needs."""
        path = _write_registry(
            tmp_path / "seeds.yaml",
            [
                {
                    "id": "A",
                    "scheduler_rng_seed": 1,
                    "sample_index_rng_seed": 2,
                    "model_seed": 3,
                    "cohorts": ["2026-09-C0", "2026-09-C1"],
                }
            ],
        )
        assert load_seed_sets(path)["A"].cohorts == ("2026-09-C0", "2026-09-C1")


class TestMalformedRegistries:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(SeedSetError, match="Cannot read"):
            load_seed_sets(tmp_path / "absent.yaml")

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text("seed_sets: [\n")
        with pytest.raises(SeedSetError, match="Invalid YAML"):
            load_seed_sets(path)

    def test_not_a_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text("- just\n- a\n- list\n")
        with pytest.raises(SeedSetError, match="must be a mapping"):
            load_seed_sets(path)

    def test_malformed_cohort_id(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "cohort": {
                        "cohort-id": "not-a-cohort",
                        "seed_sets": [
                            {
                                "id": "A",
                                "scheduler_rng_seed": 1,
                                "sample_index_rng_seed": 2,
                                "model_seed": 3,
                            }
                        ],
                    }
                }
            )
        )
        with pytest.raises(SeedSetError, match="YYYY-MM-C0/C1"):
            load_seed_sets(path)

    def test_cohort_without_seed_sets(self, tmp_path: Path) -> None:
        path = tmp_path / "seeds.yaml"
        path.write_text(yaml.safe_dump({"cohort": {"cohort-id": "2026-10-C1"}}))
        with pytest.raises(SeedSetError, match="cohort.seed_sets must be a list"):
            load_seed_sets(path)

    def test_empty_seed_set_list(self, tmp_path: Path) -> None:
        with pytest.raises(SeedSetError, match="defines no seed sets"):
            load_seed_sets(_write_registry(tmp_path / "seeds.yaml", []))

    def test_entry_without_id(self, tmp_path: Path) -> None:
        path = _write_registry(
            tmp_path / "seeds.yaml",
            [{"scheduler_rng_seed": 1, "sample_index_rng_seed": 2, "model_seed": 3}],
        )
        with pytest.raises(SeedSetError, match="has no 'id'"):
            load_seed_sets(path)

    def test_entry_missing_a_seed(self, tmp_path: Path) -> None:
        path = _write_registry(
            tmp_path / "seeds.yaml", [{"id": "A", "scheduler_rng_seed": 1, "model_seed": 3}]
        )
        with pytest.raises(SeedSetError, match="must define integer"):
            load_seed_sets(path)

    def test_entry_with_a_non_integer_seed(self, tmp_path: Path) -> None:
        path = _write_registry(
            tmp_path / "seeds.yaml",
            [
                {
                    "id": "A",
                    "scheduler_rng_seed": "not-a-number",
                    "sample_index_rng_seed": 2,
                    "model_seed": 3,
                }
            ],
        )
        with pytest.raises(SeedSetError, match="must define integer"):
            load_seed_sets(path)


def _v2(path: Path, cohorts: dict) -> Path:
    path.write_text(yaml.safe_dump({"version": 2.0, "cohorts": cohorts}))
    return path


def _s(set_id: str, a: int, b: int, c: int) -> dict:
    return {
        "id": set_id,
        "scheduler_rng_seed": a,
        "sample_index_rng_seed": b,
        "model_seed": c,
    }


class TestCohortKeyedShape:
    def test_sets_are_rebuilt_from_their_cohorts(self, tmp_path: Path) -> None:
        z, y = _s("Z", 1, 2, 3), _s("Y", 4, 5, 6)
        path = _v2(
            tmp_path / "s.yaml",
            {"2027-03-C0": [z], "2027-03-C1": [z, y], "2027-04-C0": [z, y]},
        )
        sets = load_seed_sets(path)
        assert list(sets) == ["Z", "Y"]
        assert sets["Z"].cohorts == ("2027-03-C0", "2027-03-C1", "2027-04-C0")
        assert sets["Y"].cohorts == ("2027-03-C1", "2027-04-C0")
        assert sets["Z"].seeds == {
            "scheduler_rng_seed": 1,
            "sample_index_rng_seed": 2,
            "model_seed": 3,
        }

    def test_mismatched_copies_are_rejected(self, tmp_path: Path) -> None:
        path = _v2(
            tmp_path / "s.yaml",
            {"2027-03-C0": [_s("Z", 1, 2, 3)], "2027-03-C1": [_s("Z", 1, 2, 4)]},
        )
        with pytest.raises(SeedSetError, match="different seeds") as info:
            load_seed_sets(path)
        assert "2027-03-C0" in str(info.value)
        assert "2027-03-C1" in str(info.value)

    def test_malformed_cohort_key_is_rejected(self, tmp_path: Path) -> None:
        path = _v2(tmp_path / "s.yaml", {"2026-13-C0": [_s("Z", 1, 2, 3)]})
        with pytest.raises(SeedSetError, match="YYYY-MM-C0/C1"):
            load_seed_sets(path)

    def test_non_string_cohort_key_is_rejected(self, tmp_path: Path) -> None:
        path = _v2(tmp_path / "s.yaml", {2027: [_s("Z", 1, 2, 3)]})
        with pytest.raises(SeedSetError, match="YYYY-MM-C0/C1"):
            load_seed_sets(path)

    def test_cohort_that_is_not_a_list_is_rejected(self, tmp_path: Path) -> None:
        path = _v2(tmp_path / "s.yaml", {"2027-03-C0": None})
        with pytest.raises(SeedSetError, match="must be a list"):
            load_seed_sets(path)

    def test_duplicate_set_in_one_cohort_is_rejected(self, tmp_path: Path) -> None:
        z = _s("Z", 1, 2, 3)
        path = _v2(tmp_path / "s.yaml", {"2027-03-C0": [z, z]})
        with pytest.raises(SeedSetError, match="twice"):
            load_seed_sets(path)

    def test_empty_cohort_is_allowed(self, tmp_path: Path) -> None:
        path = _v2(tmp_path / "s.yaml", {"2027-03-C0": [_s("Z", 1, 2, 3)], "2027-03-C1": []})
        assert load_seed_sets(path)["Z"].cohorts == ("2027-03-C0",)

    def test_no_sets_at_all_is_rejected(self, tmp_path: Path) -> None:
        path = _v2(tmp_path / "s.yaml", {"2027-03-C0": []})
        with pytest.raises(SeedSetError, match="defines no seed sets"):
            load_seed_sets(path)

    def test_entry_errors_keep_their_wording(self, tmp_path: Path) -> None:
        no_id = _v2(tmp_path / "a.yaml", {"2027-03-C0": [{"scheduler_rng_seed": 1}]})
        with pytest.raises(SeedSetError, match="has no 'id'"):
            load_seed_sets(no_id)
        no_seed = _v2(tmp_path / "b.yaml", {"2027-03-C0": [{"id": "Z"}]})
        with pytest.raises(SeedSetError, match="must define integer"):
            load_seed_sets(no_seed)

    @pytest.mark.parametrize("bad", ["3", 3.0, True])
    def test_copy_with_a_non_integer_seed_is_rejected(self, tmp_path: Path, bad: object) -> None:
        """A coerced copy must not pass for the real one (``"3"``/``3.0``/``True`` == 3)."""
        path = _v2(
            tmp_path / "s.yaml",
            {
                "2027-03-C0": [_s("Z", 1, 2, 3)],
                "2027-03-C1": [{**_s("Z", 1, 2, 3), "model_seed": bad}],
            },
        )
        with pytest.raises(SeedSetError, match="must define integer"):
            load_seed_sets(path)

    def test_missing_seed_error_names_the_cohort(self, tmp_path: Path) -> None:
        z = _s("Z", 1, 2, 3)
        path = _v2(
            tmp_path / "s.yaml",
            {"2027-03-C0": [z], "2027-03-C1": [{"id": "Z", "model_seed": 3}]},
        )
        with pytest.raises(SeedSetError, match="must define integer") as info:
            load_seed_sets(path)
        assert "cohorts.2027-03-C1[0]" in str(info.value)

    def test_cohorts_must_be_a_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "s.yaml"
        path.write_text(yaml.safe_dump({"cohorts": []}))
        with pytest.raises(SeedSetError, match="must be a mapping"):
            load_seed_sets(path)
