# SPDX-FileCopyrightText: Copyright (c) 2024 MLCommons
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for models.aggregate validators — cross-file rule checks."""

from __future__ import annotations

import json

import pytest

from submission_checker.models import (
    DATASET_SIZE,
    MIN_QUERY_COUNT,
    AccuracyResult,
    PercentileStats,
    PointConfig,
    PointResult,
    PointSummary,
    RegionPlacement,
    RuntimeSettings,
    Severity,
    compute_regions,
)

from .conftest import (
    _REGIONS,
    _TPOT_P90_NS,
    _config,
    _model_ctx,
    _summary,
)

# ---------------------------------------------------------------------------
# Local helpers (specific to aggregate tests)
# ---------------------------------------------------------------------------

# Derived values for the default _summary():
#   total_output_tokens = 500_000, duration_ns = 1_200_000_000_000 (1200 s)
#   system_tps = 500_000 / 1200 ≈ 416.667 tok/s
#   tps_per_user (concurrency=64) ≈ 6.5104 tok/s/user


def _summary_with(**extras) -> PointSummary:
    """Return the default summary but with extra fields stored for consistency checks."""
    return PointSummary(
        n_samples_completed=1000,
        n_samples_issued=1000,
        n_samples_failed=0,
        duration_ns=1_200_000_000_000.0,
        ttft=PercentileStats(
            total=0.0,
            percentiles={"50": 150_000_000.0, "90": 270_000_000.0, "95": 300_000_000.0},
        ),
        tpot=PercentileStats(total=0.0, percentiles={"90": _TPOT_P90_NS}),
        output_sequence_lengths=PercentileStats(total=500_000.0),
        **extras,
    )


def _config_with_dataset(dataset: str, concurrency: int = 64) -> PointConfig:
    return PointConfig(
        concurrency=concurrency,
        dataset=dataset,
        runtime_settings=RuntimeSettings(
            min_duration_ms=1_200_000,
            runtime=RuntimeSettings.Runtime(scheduler_random_seed=42, dataloader_random_seed=42),
        ),
    )


# ---------------------------------------------------------------------------
# PointResult validators
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunDurationValidator:
    def test_short_duration_warns(self, tmp_path):
        config = _config(concurrency=64)
        short = _summary(duration_ns=100_000_000_000.0)  # 100 s — below any minimum
        run_result = PointResult.model_validate(
            {"config": config, "summary": short, "yaml_path": tmp_path / "run_64.yaml"},
            context={"regions": _REGIONS, "summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "point-duration" and r.severity == Severity.WARNING
            for r in run_result._check_results
        )

    def test_sufficient_duration_passes(self, tmp_path):
        config = _config(concurrency=64)
        long_s = _summary(duration_ns=1_200_000_000_000.0)  # 1200 s
        run_result = PointResult.model_validate(
            {"config": config, "summary": long_s, "yaml_path": tmp_path / "run_64.yaml"},
            context={"regions": _REGIONS, "summary_path": tmp_path / "summary.json"},
        )
        assert all(
            r.severity != Severity.ERROR
            for r in run_result._check_results
            if r.rule == "point-duration"
        )

    @staticmethod
    def _duration(tmp_path, config, seconds):
        run_result = PointResult.model_validate(
            {
                "config": config,
                "summary": _summary(duration_ns=seconds * 1e9),
                "yaml_path": tmp_path / "point.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        return [r for r in run_result._check_results if r.rule == "point-duration"]

    def test_out_of_range_concurrency_still_checked(self, tmp_path):
        """§6.2 keys on concurrency alone, so a point outside the computed regions —
        reported separately by ``concurrency-in-range`` — is still held to it."""
        assert _REGIONS.margin.end < 9999
        results = self._duration(tmp_path, _config(concurrency=9999), 100)
        assert results[0].severity == Severity.WARNING

    def test_dedicated_offline_point_checked(self, tmp_path):
        """§6.2 "applies to the Offline point unchanged", even though a dedicated run's
        concurrency (the dataset cardinality) routinely sits beyond every region."""
        config = _config(concurrency=24_576).model_copy(update={"offline": "dedicated"})
        assert [r.severity for r in self._duration(tmp_path, config, 1_199)] == [Severity.WARNING]
        assert [r.severity for r in self._duration(tmp_path, config, 1_200)] == [Severity.INFO]

    @pytest.mark.parametrize(
        ("concurrency", "lp_type", "minimum_s"),
        [
            (1, "concurrency", 600),
            (32, "concurrency", 600),
            (33, "concurrency", 1_200),
            (1024, "concurrency", 1_200),
            (1, "agentic_inference", 600),
            (32, "agentic_inference", 600),
            (33, "agentic_inference", 2_400),
            (1024, "agentic_inference", 2_400),
        ],
    )
    def test_minimum_follows_section_6_2_tables(self, tmp_path, concurrency, lp_type, minimum_s):
        config = _config(concurrency=concurrency, lp_type=lp_type)
        (below,) = self._duration(tmp_path, config, minimum_s - 1)
        (at,) = self._duration(tmp_path, config, minimum_s)
        assert below.severity == Severity.WARNING
        assert at.severity == Severity.INFO

    @pytest.mark.parametrize(
        ("lp_type", "seconds", "warns"),
        [
            ("concurrency", 1_200, False),
            ("concurrency", 1_199, True),
            ("agentic_inference", 2_400, False),
            ("agentic_inference", 2_399, True),
            ("agentic_inference", 1_200, True),
        ],
    )
    def test_agentic_points_take_the_agentic_table(self, tmp_path, lp_type, seconds, warns):
        """§6.2: agentic benchmarks need 2,400 s above Ultra Low Concurrency, not 1,200 s."""
        results = self._duration(tmp_path, _config(concurrency=64, lp_type=lp_type), seconds)
        assert (results[0].severity == Severity.WARNING) is warns

    @pytest.mark.parametrize("lp_type", ["concurrency", "agentic_inference"])
    @pytest.mark.parametrize("overridden", [False, True])
    def test_minimum_ignores_region_and_c_min_override(self, tmp_path, lp_type, overridden):
        """§6.2's own example: concurrency 24 "uses the 1–32 requirements even when
        ``c_min_override=16`` places it in the Low Concurrency region"."""
        regions = compute_regions(1024, 16, c_min_overridden=overridden)
        assert regions.low_concurrency.contains(24)
        results = self._duration(tmp_path, _config(concurrency=24, lp_type=lp_type), 600)
        assert results[0].severity == Severity.INFO

    def test_message_names_table_and_tier_not_region(self, tmp_path):
        (agentic,) = self._duration(
            tmp_path, _config(concurrency=64, lp_type="agentic_inference"), 100
        )
        assert agentic.message.endswith("< minimum 2400000 ms (agentic, concurrency >32)")
        (legacy,) = self._duration(tmp_path, _config(concurrency=24), 600)
        assert legacy.message.endswith("meets minimum 600000 ms (Legacy LLM, concurrency 1–32)")

    def test_duration_cites_section_6_2(self, tmp_path):
        results = self._duration(tmp_path, _config(concurrency=64), 100)
        assert results[0].spec_ref == "§6.2"

    def test_runs_without_regions(self, tmp_path):
        """No ``C_max`` means no region boundaries, but §6.2 does not need them."""
        results = self._duration(tmp_path, _config(concurrency=64), 100)
        assert [r.severity for r in results] == [Severity.WARNING]


@pytest.mark.unit
class TestMetricConsistencyValidator:
    def test_zero_duration_errors(self, tmp_path):
        config = _config(concurrency=64)
        run_result = PointResult.model_validate(
            {
                "config": config,
                "summary": _summary(duration_ns=0.0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-duration" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_negative_duration_errors(self, tmp_path):
        config = _config(concurrency=64)
        run_result = PointResult.model_validate(
            {
                "config": config,
                "summary": _summary(duration_ns=-1.0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-duration" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_accounting_mismatch_errors(self, tmp_path):
        config = _config(concurrency=64)
        run_result = PointResult.model_validate(
            {
                "config": config,
                "summary": _summary(n_completed=990, n_issued=1000, n_failed=5),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        # completed(990) + failed(5) = 995 ≠ issued(1000)
        assert any(
            r.rule == "metric-consistency-accounting" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_valid_summary_passes(self, tmp_path):
        config = _config(concurrency=64)
        run_result = PointResult.model_validate(
            {"config": config, "summary": _summary(), "yaml_path": tmp_path / "run_64.yaml"},
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert all(r.severity != Severity.ERROR for r in run_result._check_results)

    def test_negative_output_tokens_errors(self, tmp_path):
        """Negative output token total must produce a metric-consistency-output-tokens error."""
        config = _config(concurrency=64)
        run_result = PointResult.model_validate(
            {
                "config": config,
                "summary": _summary(total_tokens=-1.0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-output-tokens" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )


@pytest.mark.unit
class TestTpsConsistencyValidator:
    def test_system_tps_derivable_ok(self, tmp_path):
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary(),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-system-tps" and r.severity != Severity.ERROR
            for r in run_result._check_results
        )

    def test_system_tps_stored_match_ok(self, tmp_path):
        """Stored system_tps matching derived value within 1% passes."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary_with(system_tps=416.67),  # derived ≈ 416.667
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-system-tps" and r.severity != Severity.ERROR
            for r in run_result._check_results
        )

    def test_system_tps_stored_mismatch_errors(self, tmp_path):
        """Stored system_tps differing from derived by >1% is an error."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary_with(system_tps=999.0),  # derived ≈ 416.667
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-system-tps" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_tps_per_user_derivable_ok(self, tmp_path):
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary(),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-tps-per-user" and r.severity != Severity.ERROR
            for r in run_result._check_results
        )

    def test_tps_per_user_stored_match_ok(self, tmp_path):
        """Stored tps_per_user matching 1000 / tpot_p90_ms within 1% passes."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary_with(tps_per_user=200.0),  # 1000 / 5 ms
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-tps-per-user" and r.severity != Severity.ERROR
            for r in run_result._check_results
        )

    def test_tps_per_user_stored_mismatch_errors(self, tmp_path):
        """Stored tps_per_user differing from 1000 / tpot_p90_ms by >1% is an error."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary_with(tps_per_user=999.0),  # derived = 200.0
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-tps-per-user" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_tps_per_user_is_independent_of_concurrency(self, tmp_path):
        """v1.0 derives the metric from TPOT P90, so concurrency no longer divides.

        This is why the old ``concurrency=0`` divide-by-zero case is gone: nothing in
        the formula reads concurrency any more.
        """
        results = [
            PointResult.model_validate(
                {
                    "config": _config(concurrency=c),
                    "summary": _summary_with(tps_per_user=200.0),
                    "yaml_path": tmp_path / f"run_{c}.yaml",
                },
                context={"summary_path": tmp_path / "summary.json"},
            )
            for c in (1, 64, 1024)
        ]
        for run_result in results:
            assert not [
                r
                for r in run_result._check_results
                if r.rule == "metric-consistency-tps-per-user" and r.severity == Severity.ERROR
            ]

    def test_missing_tpot_p90_errors(self, tmp_path):
        """§9.1: the reported TPOT P90 is the metric's only source, so it must exist."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary(tpot_p90_ns=None),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-tpot-p90" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_non_positive_tpot_p90_errors(self, tmp_path):
        """§9.1 requires the P90 to be finite and strictly positive."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary(tpot_p90_ns=0.0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "metric-consistency-tpot-p90" and r.severity == Severity.ERROR
            for r in run_result._check_results
        )

    def test_tps_per_user_skipped_when_tpot_p90_missing(self, tmp_path):
        """One error per defect: an absent P90 is reported once, not twice."""
        run_result = PointResult.model_validate(
            {
                "config": _config(concurrency=64),
                "summary": _summary(tpot_p90_ns=None),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert not [
            r for r in run_result._check_results if r.rule == "metric-consistency-tps-per-user"
        ]


@pytest.mark.unit
class TestMinQueryCountValidator:
    def test_meets_minimum_ok(self, tmp_path):
        for dataset, min_q in MIN_QUERY_COUNT.items():
            run_result = PointResult.model_validate(
                {
                    "config": _config_with_dataset(dataset),
                    "summary": _summary(n_completed=min_q, n_issued=min_q),
                    "yaml_path": tmp_path / "run_64.yaml",
                },
                context={"summary_path": tmp_path / "summary.json"},
            )
            assert any(
                r.rule == "min-query-count" and r.severity != Severity.ERROR
                for r in run_result._check_results
            ), f"Expected ok for dataset '{dataset}' with {min_q} completed"

    def test_below_minimum_errors(self, tmp_path):
        for dataset, min_q in MIN_QUERY_COUNT.items():
            if min_q == 0:
                continue
            run_result = PointResult.model_validate(
                {
                    "config": _config_with_dataset(dataset),
                    "summary": _summary(n_completed=min_q - 1),
                    "yaml_path": tmp_path / "run_64.yaml",
                },
                context={"summary_path": tmp_path / "summary.json"},
            )
            assert any(
                r.rule == "min-query-count" and r.severity == Severity.ERROR
                for r in run_result._check_results
            ), f"Expected error for dataset '{dataset}' with {min_q - 1} completed"

    def test_unknown_dataset_warns(self, tmp_path):
        """A dataset with no known size is reported as unchecked, never silently passed."""
        run_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("unknown-dataset-xyz"),
                "summary": _summary(n_completed=0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        results = [r for r in run_result._check_results if r.rule == "min-query-count"]
        assert [(r.severity, r.key) for r in results] == [(Severity.WARNING, "warn")]
        assert "unknown-dataset-xyz" in results[0].message

    def test_size_and_minimum_maps_name_the_same_datasets(self):
        assert set(DATASET_SIZE) == set(MIN_QUERY_COUNT)

    def test_preset_suffix_uses_base_dataset(self, tmp_path):
        """``cnn_dailymail::llama3_8b`` is checked against ``cnn_dailymail``'s size."""
        size = DATASET_SIZE["cnn_dailymail"]
        for issued, bad in ((size * 10, False), (155_000, True)):
            run_result = PointResult.model_validate(
                {
                    "config": _config_with_dataset("cnn_dailymail::llama3_8b"),
                    "summary": _summary(n_completed=issued, n_issued=issued),
                    "yaml_path": tmp_path / "run_64.yaml",
                },
                context={"summary_path": tmp_path / "summary.json"},
            )
            keys = {r.key for r in run_result._check_results if r.rule == "min-query-count"}
            assert keys == ({"fail-2"} if bad else {"pass"})

    def test_aime25_boundary(self, tmp_path):
        """aime25 requires 30 queries — 29 fails, 30 passes."""
        base = {"yaml_path": tmp_path / "run_64.yaml"}
        ctx = {"summary_path": tmp_path / "summary.json"}

        fail = PointResult.model_validate(
            {"config": _config_with_dataset("aime25"), "summary": _summary(n_completed=29), **base},
            context=ctx,
        )
        assert any(
            r.rule == "min-query-count" and r.severity == Severity.ERROR
            for r in fail._check_results
        )

        ok_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("aime25"),
                "summary": _summary(n_completed=30, n_issued=30),
                **base,
            },
            context=ctx,
        )
        assert not any(
            r.rule == "min-query-count" and r.severity == Severity.ERROR
            for r in ok_result._check_results
        )

    def test_gpqa_boundary(self, tmp_path):
        """gpqa requires 198 queries — 197 fails, 198 passes."""
        base = {"yaml_path": tmp_path / "run_64.yaml"}
        ctx = {"summary_path": tmp_path / "summary.json"}

        fail = PointResult.model_validate(
            {"config": _config_with_dataset("gpqa"), "summary": _summary(n_completed=197), **base},
            context=ctx,
        )
        assert any(
            r.rule == "min-query-count" and r.severity == Severity.ERROR
            for r in fail._check_results
        )

        ok_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("gpqa"),
                "summary": _summary(n_completed=198, n_issued=198),
                **base,
            },
            context=ctx,
        )
        assert not any(
            r.rule == "min-query-count" and r.severity == Severity.ERROR
            for r in ok_result._check_results
        )

    @pytest.mark.parametrize("passes", [1, 2, 3])
    def test_issued_whole_multiple_ok(self, tmp_path, passes):
        """§6.4: issuing a positive whole number of dataset passes is accepted."""
        issued = 198 * passes
        run_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("gpqa"),
                "summary": _summary(n_completed=issued, n_issued=issued),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        results = [r for r in run_result._check_results if r.rule == "min-query-count"]
        assert results and all(r.severity != Severity.ERROR for r in results)

    @pytest.mark.parametrize("issued", [99, 247, 341, 445])
    def test_issued_fractional_multiple_errors(self, tmp_path, issued):
        """§6.4: 0.5, 1.25, 1.72 and 2.25 dataset passes are all rejected (#167)."""
        run_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("gpqa"),
                "summary": _summary(n_completed=198, n_issued=issued, n_failed=0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        assert any(
            r.rule == "min-query-count" and r.severity == Severity.ERROR and r.key == "fail-2"
            for r in run_result._check_results
        )

    def test_remainder_visible_when_one_sample_short(self, tmp_path):
        """A run one sample short of a full pass must not read as "1 × dataset size"."""
        size = DATASET_SIZE["open_orca"]
        run_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("open_orca"),
                "summary": _summary(n_completed=size, n_issued=size - 1, n_failed=0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        (fail,) = [r for r in run_result._check_results if r.key == "fail-2"]
        assert f"0 full passes of dataset size {size} + {size - 1} left over" in fail.message

    def test_issued_zero_reports_not_recorded(self, tmp_path):
        """§6.4: 0 issued (the field's unrecorded default) fails with its own message."""
        run_result = PointResult.model_validate(
            {
                "config": _config_with_dataset("gpqa"),
                "summary": _summary(n_completed=198, n_issued=0, n_failed=0),
                "yaml_path": tmp_path / "run_64.yaml",
            },
            context={"summary_path": tmp_path / "summary.json"},
        )
        results = [r for r in run_result._check_results if r.rule == "min-query-count"]
        assert [(r.severity, r.key) for r in results] == [(Severity.ERROR, "fail-3")]
        assert "not recorded" in results[0].message


# ---------------------------------------------------------------------------
# ModelContext validators
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunCountValidator:
    def test_too_few(self, tmp_path):
        ctx = _model_ctx(tmp_path, all_point_count=3)
        assert any(
            r.rule == "point-count" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    def test_cap_exceeded(self, tmp_path):
        ctx = _model_ctx(tmp_path, all_point_count=33)
        assert any(
            r.rule == "point-cap" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    def test_valid_count(self, tmp_path):
        ctx = _model_ctx(tmp_path, all_point_count=10)
        assert all(
            r.severity != Severity.ERROR
            for r in ctx._check_results
            if r.rule in ("point-count", "point-cap")
        )


_COVERAGE_RULES = {
    "low-concurrency-coverage",
    "med-concurrency-coverage",
    "high-concurrency-coverage",
}


@pytest.mark.unit
class TestRegionalCoverageValidator:
    def test_no_runs_all_regions_missing(self, tmp_path):
        ctx = _model_ctx(tmp_path, valid_points=[])
        errors = {
            r.rule
            for r in ctx._check_results
            if r.severity == Severity.ERROR and r.rule in _COVERAGE_RULES
        }
        assert errors == _COVERAGE_RULES

    def test_no_runs_also_fails_ultra_low_coverage(self, tmp_path):
        ctx = _model_ctx(tmp_path, valid_points=[])
        assert any(
            r.rule == "ultra-low-concurrency-coverage" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_ultra_low_covered_by_point_at_or_below_32(self, tmp_path):
        yaml_path = tmp_path / "llama3-70b" / "r16" / "point.yaml"
        ctx = _model_ctx(tmp_path, valid_points=[(yaml_path, _config(concurrency=16))])
        assert all(
            r.severity != Severity.ERROR
            for r in ctx._check_results
            if r.rule == "ultra-low-concurrency-coverage"
        )

    def test_ultra_low_missing_when_lowest_point_exceeds_32(self, tmp_path):
        """Checked against the fixed 1–32 band, not the derived low_latency region."""
        yaml_path = tmp_path / "llama3-70b" / "r64" / "point.yaml"
        ctx = _model_ctx(tmp_path, valid_points=[(yaml_path, _config(concurrency=64))])
        assert any(
            r.rule == "ultra-low-concurrency-coverage" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_all_three_regions_covered(self, tmp_path):
        """_REGIONS is (C_max=1024, C_min=32): low 33–42, med 43–131, high 132–1024."""
        valid_points = [
            (tmp_path / f"r{c}" / "point.yaml", _config(concurrency=c)) for c in (16, 40, 100, 512)
        ]
        ctx = _model_ctx(tmp_path, valid_points=valid_points)
        assert not [
            r
            for r in ctx._check_results
            if r.severity == Severity.ERROR and r.rule in _COVERAGE_RULES
        ]

    def test_margin_point_does_not_cover_high_concurrency(self, tmp_path):
        """§5.4: "the margin does not affect the required point distribution"."""
        valid_points = [
            (tmp_path / f"r{c}" / "point.yaml", _config(concurrency=c)) for c in (16, 40, 100, 1100)
        ]
        ctx = _model_ctx(tmp_path, valid_points=valid_points)
        assert any(
            r.rule == "high-concurrency-coverage" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_coverage_skipped_without_a_c_min_basis(self, tmp_path):
        """regions=None means no point parsed; region-basis reports that separately."""
        ctx = _model_ctx(tmp_path, valid_points=[], regions=None)
        assert not [r for r in ctx._check_results if r.rule in _COVERAGE_RULES]


@pytest.mark.unit
class TestRegionPlacement:
    """The region-dependent point rules, which need the frontier's derived C_min."""

    def _placement(self, tmp_path, concurrency, region=None, regions=_REGIONS):
        return RegionPlacement(
            config=_config(concurrency=concurrency, region=region),
            regions=regions,
            yaml_path=tmp_path / f"r{concurrency}" / "point.yaml",
        )

    def test_out_of_range_errors(self, tmp_path):
        placement = self._placement(tmp_path, 9999)
        assert any(
            r.rule == "concurrency-in-range" and r.severity == Severity.ERROR
            for r in placement._check_results
        )

    def test_in_range_passes(self, tmp_path):
        placement = self._placement(tmp_path, 64)
        assert all(
            r.severity != Severity.ERROR
            for r in placement._check_results
            if r.rule == "concurrency-in-range"
        )

    def test_margin_point_is_in_range(self, tmp_path):
        """The 10% margin is a valid place to measure, just not a covering one."""
        placement = self._placement(tmp_path, 1100)
        assert all(
            r.severity != Severity.ERROR
            for r in placement._check_results
            if r.rule == "concurrency-in-range"
        )
        assert placement.covered_region != "high_concurrency"

    def test_declared_region_matching_concurrency_passes(self, tmp_path):
        placement = self._placement(tmp_path, 64, region="med_concurrency")
        assert any(
            r.rule == "region-placement" and r.severity != Severity.ERROR
            for r in placement._check_results
        )

    def test_declared_region_mismatch_warns(self, tmp_path):
        placement = self._placement(tmp_path, 64, region="low_latency")
        assert any(
            r.rule == "region-placement" and r.severity == Severity.WARNING
            for r in placement._check_results
        )

    def test_submitters_choice_is_not_cross_checked(self, tmp_path):
        placement = self._placement(tmp_path, 64, region="submitters_choice")
        assert not [r for r in placement._check_results if r.rule == "region-placement"]

    def test_absent_region_is_not_cross_checked(self, tmp_path):
        placement = self._placement(tmp_path, 64)
        assert not [r for r in placement._check_results if r.rule == "region-placement"]

    def test_out_of_range_suppresses_the_placement_warning(self, tmp_path):
        """One error per defect: a 9999-point is out of range, not mis-declared."""
        placement = self._placement(tmp_path, 9999, region="low_latency")
        assert not [r for r in placement._check_results if r.rule == "region-placement"]


@pytest.mark.unit
class TestConfigConsistencyValidator:
    def test_inconsistent_datasets(self, tmp_path):
        c1 = PointConfig(
            concurrency=64,
            dataset="open_orca",
            runtime_settings=RuntimeSettings(
                runtime=RuntimeSettings.Runtime(scheduler_random_seed=42, dataloader_random_seed=42)
            ),
        )
        c2 = PointConfig(
            concurrency=128,
            dataset="cnn_dailymail",
            runtime_settings=RuntimeSettings(
                runtime=RuntimeSettings.Runtime(scheduler_random_seed=42, dataloader_random_seed=42)
            ),
        )
        s = _summary()
        ctx = _model_ctx(tmp_path, loaded_points=[(c1, s), (c2, s)])
        assert any(
            r.rule == "config-consistency-dataset" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_empty_results_skips(self, tmp_path):
        ctx = _model_ctx(tmp_path, loaded_points=[])
        # config-consistency-dataset should not appear when loaded_points is empty
        assert not any(r.rule == "config-consistency-dataset" for r in ctx._check_results)


@pytest.mark.unit
class TestAccuracyGateValidator:
    def test_no_accuracy_result_skips(self, tmp_path):
        ctx = _model_ctx(tmp_path, accuracy_result=None)
        assert not any(r.rule == "accuracy-gate" for r in ctx._check_results)

    def test_unknown_model_emits_warning(self, tmp_path):
        # default model_name "llama3-70b" has no known thresholds
        ar = AccuracyResult({"ds": {"score": {"rouge1": "39.0"}}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar)
        assert any(
            r.rule == "accuracy-gate" and r.severity == Severity.WARNING for r in ctx._check_results
        )

    def test_passed_accuracy_gate(self, tmp_path):
        # rouge1 = 39.0 > threshold 38.3914 for llama3.1-8b
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "score": {"rouge1": "39.0", "rouge2": "16.0", "rougeL": "25.0"}
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert any(
            r.rule == "accuracy-gate" and r.severity == Severity.INFO for r in ctx._check_results
        )
        assert not any(
            r.rule == "accuracy-gate" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    def test_failed_accuracy_gate(self, tmp_path):
        # rouge1 = 30.0 < threshold 38.3914 for llama3.1-8b
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "score": {"rouge1": "30.0", "rouge2": "12.0", "rougeL": "20.0"}
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert any(
            r.rule == "accuracy-gate" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    def test_sample_count_passes(self, tmp_path):
        # 13368 == min_queries for llama3.1-8b → ok
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "num_samples": 13368,
                    "score": {"rouge1": "39.0"},
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert any(
            r.rule == "accuracy-sample-count" and r.severity != Severity.ERROR
            for r in ctx._check_results
        )
        assert not any(
            r.rule == "accuracy-sample-count" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_sample_count_fails(self, tmp_path):
        # 1000 < 13368 min_queries for llama3.1-8b → error
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "num_samples": 1000,
                    "score": {"rouge1": "39.0"},
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert any(
            r.rule == "accuracy-sample-count" and r.severity == Severity.ERROR
            for r in ctx._check_results
        )

    def test_sample_count_missing_skips(self, tmp_path):
        # no num_samples field → no accuracy-sample-count check
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "score": {"rouge1": "39.0"},
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert not any(r.rule == "accuracy-sample-count" for r in ctx._check_results)

    def test_scalar_score_gated_as_single_metric_passes(self, tmp_path):
        # Endpoints results.json exposes a single *unnamed* scalar `score`
        # (== exact_match for deepseek). With a single-metric threshold it is gated
        # as that metric — with a warning — and 81.3355 ≥ 0.99*81.3582 (80.5446) passes.
        ar = AccuracyResult({"deepseek_r1_accuracy": {"num_samples": 4388, "score": 81.3355}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="deepseek_r1-torch-fp4")
        assert any(
            r.rule == "accuracy-gate"
            and r.severity == Severity.WARNING
            and "unnamed scalar" in r.message
            for r in ctx._check_results
        )
        assert any(
            r.rule == "accuracy-gate" and r.severity == Severity.INFO and "exact_match" in r.message
            for r in ctx._check_results
        )
        assert not any(
            r.rule == "accuracy-gate" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    def test_scalar_score_gated_as_single_metric_fails(self, tmp_path):
        # 70.0 < 0.99*81.3582 (80.5446) → the mapped exact_match gate errors.
        ar = AccuracyResult({"deepseek_r1_accuracy": {"num_samples": 4388, "score": 70.0}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="deepseek_r1-torch-fp4")
        assert any(
            r.rule == "accuracy-gate"
            and r.severity == Severity.ERROR
            and "exact_match" in r.message
            for r in ctx._check_results
        )

    def test_scalar_score_not_mapped_for_multimetric_model(self, tmp_path):
        # llama3.1-8b declares 5 metrics, so a bare scalar `score` is ambiguous and
        # must NOT be mapped — no scalar warning, and no metric comparison fires.
        ar = AccuracyResult({"cnn_dailymail::llama3_8b": {"num_samples": 13368, "score": 39.0}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        assert not any(
            r.rule == "accuracy-gate" and "unnamed scalar" in r.message for r in ctx._check_results
        )
        assert not any(
            r.rule == "accuracy-gate" and r.severity in (Severity.INFO, Severity.ERROR)
            for r in ctx._check_results
        )

    # gpt-oss reports per-subset *fractional* scores; the gate aggregates them
    # (sample-weighted), rescales 0–1 → percentage, and gates one value (like inference).
    _GPTOSS = {
        "livecodebench::gptoss": {"num_samples": 1055, "score": 0.8458135860979463},
        "aime25::gptoss": {"num_samples": 30, "score": 0.7625},
        "gpqa::gptoss": {"num_samples": 198, "score": 0.7515151515151515},
    }

    def test_multidataset_aggregates_and_rescales_fractional_score(self, tmp_path):
        ctx = _model_ctx(
            tmp_path, accuracy_result=AccuracyResult(self._GPTOSS), model_name="gpt-oss-120b"
        )
        # sample-weighted mean ≈ 0.8293 → 82.93% ≥ 82.2987 → PASS (no gate error)
        assert any(
            r.rule == "accuracy-gate" and r.severity == Severity.INFO and "exact_match" in r.message
            for r in ctx._check_results
        )
        assert not any(
            r.rule == "accuracy-gate" and r.severity == Severity.ERROR for r in ctx._check_results
        )

    @staticmethod
    def _report(entries: dict[str, dict], native: bool) -> AccuracyResult:
        """*entries* as a legacy keyed report, or as the client's native list.

        The client's native entries name the sample fields ``unit_samples`` and
        ``num_repeats``; the legacy keyed form used ``num_samples`` and ``n_repeats``.
        """
        if not native:
            return AccuracyResult.model_validate(entries)
        renamed = {"num_samples": "unit_samples", "n_repeats": "num_repeats"}
        return AccuracyResult.model_validate(
            {
                "accuracy_scores": [
                    {"dataset_name": name, **{renamed.get(k, k): v for k, v in entry.items()}}
                    for name, entry in entries.items()
                ]
            }
        )

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("timing_metadata", [{}, {"osl_tokenize_s": 19.085}])
    def test_null_dataset_score_rejects_incomplete_aggregate(
        self, tmp_path, native, timing_metadata
    ):
        # Even if the other datasets score perfectly, an unscored dataset must
        # not disappear from the composite score or turn timing data into metrics.
        entries = {
            "aime25::gptoss": {"num_samples": 30, "n_repeats": 8, "score": 1.0},
            "gpqa::gptoss": {"num_samples": 198, "n_repeats": 5, "score": 1.0},
            "livecodebench::gptoss": {
                "num_samples": 1055,
                "n_repeats": 3,
                "score": None,
                **timing_metadata,
            },
        }
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, native), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert any(
            r.severity == Severity.ERROR and "livecodebench::gptoss" in r.message for r in gates
        )
        assert not any(r.severity == Severity.INFO for r in gates)

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("timing_metadata", [{}, {"osl_tokenize_s": 19.085}])
    def test_null_inline_score_does_not_block_accuracy_gate(
        self, tmp_path, native, timing_metadata
    ):
        # The inline entry is the performance run's own score, not an accuracy run
        # (§4.3), so a null there must neither raise the unscored error nor stop the
        # accuracy datasets from being gated.
        entries = {
            "aime25::gptoss": {"num_samples": 30, "n_repeats": 8, "score": 1.0},
            "gpqa::gptoss": {"num_samples": 198, "n_repeats": 5, "score": 1.0},
            "livecodebench::gptoss": {"num_samples": 1055, "n_repeats": 3, "score": 1.0},
            "performance": {
                "num_samples": 6396,
                "n_repeats": 1,
                "score": None,
                "dataset_type": "performance",
                **timing_metadata,
            },
        }
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, native), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "exact_match" in r.message for r in gates)

    @pytest.mark.parametrize("native", [False, True])
    def test_incomplete_dataset_score_rejects_aggregate(self, tmp_path, native):
        # DeepSeek-R1 with LiveCodeBench unscored: the client still writes the text
        # subsets' score, which would pass on its own, and marks it `complete: false`.
        entries = {"deepseek_r1_accuracy": {"num_samples": 4388, "score": 85.0, "complete": False}}
        ctx = _model_ctx(
            tmp_path,
            accuracy_result=self._report(entries, native),
            model_name="deepseek_r1-torch-fp4",
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert any(
            r.severity == Severity.ERROR
            and "incomplete" in r.message
            and "deepseek_r1_accuracy" in r.message
            for r in gates
        )
        assert not any(r.severity == Severity.INFO for r in gates)

    def test_incomplete_dataset_named_alone_among_complete_ones(self, tmp_path):
        entries = {
            "aime25::gptoss": {"num_samples": 30, "score": 1.0, "complete": True},
            "gpqa::gptoss": {"num_samples": 198, "score": 1.0, "complete": True},
            "livecodebench::gptoss": {"num_samples": 1055, "score": 1.0, "complete": False},
        }
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        errors = [
            r
            for r in ctx._check_results
            if r.rule == "accuracy-gate" and r.severity == Severity.ERROR
        ]
        assert len(errors) == 1
        assert "livecodebench::gptoss" in errors[0].message
        assert "aime25::gptoss" not in errors[0].message
        assert "gpqa::gptoss" not in errors[0].message

    def test_null_and_incomplete_score_reported_once_as_unscored(self, tmp_path):
        # The client sets `complete: false` on a null score too; one error is enough.
        entries = {"deepseek_r1_accuracy": {"num_samples": 4388, "score": None, "complete": False}}
        ctx = _model_ctx(
            tmp_path,
            accuracy_result=self._report(entries, True),
            model_name="deepseek_r1-torch-fp4",
        )
        errors = [
            r
            for r in ctx._check_results
            if r.rule == "accuracy-gate" and r.severity == Severity.ERROR
        ]
        assert len(errors) == 1
        assert "null score" in errors[0].message

    @pytest.mark.parametrize("complete", [True, None])
    def test_complete_or_absent_flag_still_gated(self, tmp_path, complete):
        # `complete: true`, or no flag at all (older clients), is gated as before.
        flag = {} if complete is None else {"complete": complete}
        entries = {"deepseek_r1_accuracy": {"num_samples": 4388, "score": 85.0, **flag}}
        ctx = _model_ctx(
            tmp_path,
            accuracy_result=self._report(entries, True),
            model_name="deepseek_r1-torch-fp4",
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "exact_match" in r.message for r in gates)

    def test_incomplete_inline_score_does_not_block_accuracy_gate(self, tmp_path):
        # The inline entry is not an accuracy run (§4.3), so its flag is not gated here.
        entries = {
            "aime25::gptoss": {"num_samples": 30, "n_repeats": 8, "score": 1.0},
            "gpqa::gptoss": {"num_samples": 198, "n_repeats": 5, "score": 1.0},
            "livecodebench::gptoss": {"num_samples": 1055, "n_repeats": 3, "score": 1.0},
            "performance": {
                "num_samples": 6396,
                "score": 0.5,
                "complete": False,
                "dataset_type": "performance",
            },
        }
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)

    @staticmethod
    def _gptoss_with_inline(accuracy_score: float, inline_score: float) -> dict[str, dict]:
        """gpt-oss accuracy datasets plus the inline entry, at the client's run shape."""
        return {
            "aime25::gptoss": {"num_samples": 30, "n_repeats": 8, "score": accuracy_score},
            "gpqa::gptoss": {"num_samples": 198, "n_repeats": 5, "score": accuracy_score},
            "livecodebench::gptoss": {
                "num_samples": 1055,
                "n_repeats": 3,
                "score": accuracy_score,
            },
            "performance": {
                "num_samples": 6396,
                "n_repeats": 1,
                "score": inline_score,
                "dataset_type": "performance",
            },
        }

    @pytest.mark.parametrize("native", [False, True])
    def test_low_inline_score_does_not_sink_the_accuracy_mean(self, tmp_path, native):
        # Averaged in, 0.50 over 6396 samples would pull 85% down to about 56%.
        entries = self._gptoss_with_inline(accuracy_score=0.85, inline_score=0.50)
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, native), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "= 85.0000" in r.message for r in gates)

    @pytest.mark.parametrize("native", [False, True])
    def test_high_inline_score_does_not_lift_a_failing_mean(self, tmp_path, native):
        # Averaged in, 1.0 over 6396 samples would lift 70% above the 82.30% threshold.
        entries = self._gptoss_with_inline(accuracy_score=0.70, inline_score=1.0)
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, native), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert any(r.severity == Severity.ERROR and "= 70.0000" in r.message for r in gates)

    def test_inline_samples_are_not_counted_as_accuracy_samples(self, tmp_path):
        # Without repeats the accuracy datasets issue 1283 < 4395; the inline entry's
        # 6396 must not make up the difference.
        entries = self._gptoss_with_inline(accuracy_score=0.85, inline_score=0.85)
        for name in ("aime25::gptoss", "gpqa::gptoss", "livecodebench::gptoss"):
            del entries[name]["n_repeats"]
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        sc = [r for r in ctx._check_results if r.rule == "accuracy-sample-count"]
        assert len(sc) == 1
        assert sc[0].severity == Severity.ERROR
        assert "1283" in sc[0].message and "across 3 datasets" in sc[0].message

    def test_inline_only_point_is_not_gated_as_accuracy(self, tmp_path):
        entries = {"performance": self._gptoss_with_inline(0.85, 0.50)["performance"]}
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        assert not any(
            r.rule in ("accuracy-gate", "accuracy-sample-count") for r in ctx._check_results
        )

    @pytest.mark.parametrize("score", [float("nan"), "nan", float("inf"), float("-inf")])
    def test_non_finite_score_rejects_aggregate(self, tmp_path, score):
        entries = {"deepseek_r1_accuracy": {"num_samples": 4388, "score": score}}
        ctx = _model_ctx(
            tmp_path,
            accuracy_result=self._report(entries, True),
            model_name="deepseek_r1-torch-fp4",
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert [r.severity for r in gates] == [Severity.ERROR]
        assert "non-finite" in gates[0].message and "deepseek_r1_accuracy" in gates[0].message

    def test_nan_as_the_client_writes_it_rejects_aggregate(self, tmp_path):
        # The client writes accuracy_results.json with json.dumps, which emits a float
        # NaN as the bare literal `NaN`; json.loads reads it back as float("nan").
        text = (
            '{"accuracy_scores": [{"dataset_name": "deepseek_r1_accuracy", "score": NaN,'
            ' "unit_samples": 4388, "num_repeats": 1, "total_samples": 4388,'
            ' "complete": true, "dataset_type": "accuracy"}]}'
        )
        ctx = _model_ctx(
            tmp_path,
            accuracy_result=AccuracyResult.model_validate(json.loads(text)),
            model_name="deepseek_r1-torch-fp4",
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert any(r.severity == Severity.ERROR and "non-finite" in r.message for r in gates)
        assert not any(r.severity == Severity.INFO for r in gates)

    def test_rouge_nan_string_rejects_aggregate(self, tmp_path):
        # RougeScorer formats each metric as a string; an empty set gives "nan".
        ar = AccuracyResult(
            {
                "cnn_dailymail::llama3_8b": {
                    "num_samples": 13368,
                    "score": {"rouge1": "nan", "rouge2": "15.9", "rougeL": "nan"},
                }
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="Llama-3_1-8B-Instruct")
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert [r.severity for r in gates] == [Severity.ERROR]
        assert "rouge1=nan" in gates[0].message and "rougeL=nan" in gates[0].message
        assert "rouge2" not in gates[0].message

    def test_non_finite_inline_score_does_not_block_accuracy_gate(self, tmp_path):
        entries = self._gptoss_with_inline(accuracy_score=0.85, inline_score=float("nan"))
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "= 85.0000" in r.message for r in gates)

    @pytest.mark.parametrize("native", [False, True])
    def test_null_named_metric_rejects_aggregate(self, tmp_path, native):
        # The other two datasets would carry the mean on their own.
        entries = {
            "aime25::gptoss": {"num_samples": 30, "score": {"exact_match": 1.0}},
            "gpqa::gptoss": {"num_samples": 198, "score": {"exact_match": 1.0}},
            "livecodebench::gptoss": {"num_samples": 1055, "score": {"exact_match": None}},
        }
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, native), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert [r.severity for r in gates] == [Severity.ERROR]
        assert "livecodebench::gptoss (exact_match=null)" in gates[0].message
        assert "aime25" not in gates[0].message

    def test_null_metric_on_legacy_entry_rejects_aggregate(self, tmp_path):
        # No `score` key: the metric sits on the entry itself.
        ar = AccuracyResult({"deepseek_r1_accuracy": {"num_samples": 4388, "exact_match": None}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="deepseek_r1-torch-fp4")
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert [r.severity for r in gates] == [Severity.ERROR]
        assert "deepseek_r1_accuracy (exact_match=null)" in gates[0].message

    def test_non_numeric_scalar_score_rejects_aggregate(self, tmp_path):
        ar = AccuracyResult({"deepseek_r1_accuracy": {"num_samples": 4388, "score": "N/A"}})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="deepseek_r1-torch-fp4")
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert [r.severity for r in gates] == [Severity.ERROR]
        assert "deepseek_r1_accuracy (score='N/A')" in gates[0].message

    @pytest.mark.parametrize(
        "entry",
        [
            # tokens_per_sample is not gated for deepseek-r1.
            {"num_samples": 4388, "score": {"exact_match": 85.0, "tokens_per_sample": None}},
            # A legacy entry's other fields may be bookkeeping.
            {"num_samples": 4388, "exact_match": 85.0, "note": None},
        ],
    )
    def test_null_ungated_field_is_not_reported(self, tmp_path, entry):
        ar = AccuracyResult({"deepseek_r1_accuracy": entry})
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="deepseek_r1-torch-fp4")
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "exact_match" in r.message for r in gates)

    def test_null_named_inline_metric_does_not_block_accuracy_gate(self, tmp_path):
        entries = self._gptoss_with_inline(accuracy_score=0.85, inline_score=0.85)
        entries["performance"]["score"] = {"exact_match": None}
        ctx = _model_ctx(
            tmp_path, accuracy_result=self._report(entries, True), model_name="gpt-oss-120b"
        )
        gates = [r for r in ctx._check_results if r.rule == "accuracy-gate"]
        assert not any(r.severity == Severity.ERROR for r in gates)
        assert any(r.severity == Severity.INFO and "= 85.0000" in r.message for r in gates)

    def test_multidataset_sample_count_is_summed(self, tmp_path):
        ctx = _model_ctx(
            tmp_path, accuracy_result=AccuracyResult(self._GPTOSS), model_name="gpt-oss-120b"
        )
        sc = [r for r in ctx._check_results if r.rule == "accuracy-sample-count"]
        assert len(sc) == 1  # one aggregate check, not one per subset
        # no n_repeats → issued == unique = 1283 < required 4395 → error
        assert sc[0].severity == Severity.ERROR and "1283" in sc[0].message

    def test_sample_count_uses_issued_with_repeats(self, tmp_path):
        # gpt-oss runs each dataset with repeats; MLPerf's required count (4395) is the
        # *issued* total = Σ(num_samples × n_repeats), not unique samples (1283).
        ar = AccuracyResult(
            {
                "aime25::gptoss": {"num_samples": 30, "n_repeats": 8, "score": 0.80},
                "gpqa::gptoss": {"num_samples": 198, "n_repeats": 5, "score": 0.80},
                "livecodebench::gptoss": {"num_samples": 1055, "n_repeats": 3, "score": 0.85},
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="gpt-oss-120b")
        sc = [r for r in ctx._check_results if r.rule == "accuracy-sample-count"]
        assert len(sc) == 1
        # 30*8 + 198*5 + 1055*3 = 4395 issued ≥ 4395 → not an error
        assert sc[0].severity != Severity.ERROR and "4395" in sc[0].message

    def test_multidataset_aggregate_score_below_threshold_fails(self, tmp_path):
        ar = AccuracyResult(
            {
                "a::gptoss": {"num_samples": 100, "score": 0.50},
                "b::gptoss": {"num_samples": 100, "score": 0.50},
            }
        )
        ctx = _model_ctx(tmp_path, accuracy_result=ar, model_name="gpt-oss-120b")
        # mean 0.50 → 50% < 82.2987 → error
        assert any(
            r.rule == "accuracy-gate"
            and r.severity == Severity.ERROR
            and "exact_match" in r.message
            for r in ctx._check_results
        )
