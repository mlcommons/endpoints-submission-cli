"""Published seed sets (§4.6 Seed Rotation) and the registry that loads them.

§2.1.1 requires the client's request-issue / sample-order RNG and the per-query salt
to be seeded from a set MLCommons published for the submission's cohort, and §9.1's
"Seed-set validity" row rejects a submission whose points disagree or whose bound set
is not one of those published.

The set list ships as data (``data/seed_sets.yaml``) rather than code so a newly
published set does not need a checker release: point ``--seed-sets`` or
``$MLPERF_ENDPOINTS_SEED_SETS`` at a newer file and the check follows it.

Two registry layouts are read. The bundled file is cohort-keyed (v2): a top-level
``cohorts`` mapping lists, per cohort, every set a new submission may adopt in it, with
the seeds repeated. The set-first layouts (v1, a ``cohort:`` wrapper with a ``cohort-id``,
and the older flat ``seed_sets:`` list) are still accepted for ``--seed-sets`` overrides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .cohorts import Cohort, adoption_window

__all__ = [
    "SEED_SETS_ENV_VAR",
    "SeedSet",
    "SeedSetError",
    "bundled_seed_sets_path",
    "load_seed_sets",
]

#: Environment variable naming a replacement seed-set file.
SEED_SETS_ENV_VAR = "MLPERF_ENDPOINTS_SEED_SETS"

_BUNDLED = Path(__file__).parent / "data" / "seed_sets.yaml"

#: The RNG seed fields a set defines, in the spelling `seedset.yaml` uses.
_SEED_FIELDS = ("scheduler_rng_seed", "sample_index_rng_seed", "model_seed")


class SeedSetError(ValueError):
    """Raised when a seed-set file cannot be read or is malformed."""


@dataclass(frozen=True)
class SeedSet:
    """One published seed set.

    Attributes:
        id: The set's identifier, e.g. ``"A"``. A submission names this in every
            point's ``seed_set`` field.
        scheduler_rng_seed: Seed for the request-issue scheduler RNG.
        sample_index_rng_seed: Seed for the sample-order RNG.
        model_seed: Seed passed through to the model / per-query salt.
        cohorts: The cohorts during which a *new* submission may adopt this set
            (§4.6's four-cohort adoption window). In a cohort-keyed file these are the
            cohort keys that list the set; in a set-first file they come from the set's
            own ``cohorts`` list or are derived from the registry's ``cohort-id``. Empty
            only when a set-first file declares neither, in which case the adoption
            test cannot run.
    """

    id: str
    scheduler_rng_seed: int
    sample_index_rng_seed: int
    model_seed: int
    cohorts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def seeds(self) -> dict[str, int]:
        """The set's seeds keyed by field name, for comparison against a point."""
        return {name: getattr(self, name) for name in _SEED_FIELDS}


def bundled_seed_sets_path() -> Path:
    """Path to the seed-set file shipped with this checker."""
    return _BUNDLED


def load_seed_sets(path: Path | None = None) -> dict[str, SeedSet]:
    """Load the published seed sets from a cohort-keyed (v2) or set-first (v1) file.

    Newest override wins.

    Resolution order: the explicit *path*, then ``$MLPERF_ENDPOINTS_SEED_SETS``, then
    the bundled file.

    Args:
        path: An explicit seed-set file, e.g. from ``--seed-sets``.

    Returns:
        Every set keyed by its id.

    Raises:
        SeedSetError: If the chosen file is missing, unreadable or not valid YAML.
            For a cohort-keyed file: ``cohorts`` is not a mapping, a cohort key is not
            of the form YYYY-MM-C0/C1 or its value is not a list, a set is listed twice
            in one cohort or with different seeds in two, or no sets are defined. For a
            set-first file: no well-formed ``seed_sets`` list, or a malformed
            ``cohort-id``. In either layout, an entry lacking an id or integer seeds.
    """
    chosen = path or _env_path() or _BUNDLED
    try:
        raw = yaml.safe_load(chosen.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SeedSetError(f"Cannot read seed-set file {chosen}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise SeedSetError(f"Invalid YAML in seed-set file {chosen}: {exc}") from exc

    if isinstance(raw, dict) and "cohorts" in raw:
        if not isinstance(raw["cohorts"], dict):
            raise SeedSetError(f"{chosen}: cohorts must be a mapping of cohort to seed sets")
        return _load_cohort_keyed(chosen, raw["cohorts"])

    entries, published = _unwrap(chosen, raw)

    # Set-first layout: §4.6 states the window in terms of the publication cohort, so
    # the registry carries one `cohort-id` rather than listing the window per set (the
    # cohort-keyed layout lists each cohort's sets instead).
    cohorts: tuple[str, ...] = ()
    if published is not None:
        parsed = Cohort.parse(published)
        if parsed is None:
            raise SeedSetError(
                f"{chosen}: cohort-id {published!r} is not of the form YYYY-MM-C0/C1"
            )
        cohorts = tuple(str(c) for c in adoption_window(parsed))

    sets: dict[str, SeedSet] = {}
    for index, entry in enumerate(entries):
        set_id, seeds, fields = _parse_entry(chosen, f"seed_sets[{index}]", entry)
        # A per-set `cohorts` list overrides the derived window, so a future registry
        # that publishes sets on different schedules needs no loader change.
        explicit = fields.get("cohorts")
        if explicit is not None and not isinstance(explicit, list):
            raise SeedSetError(f"{chosen}: seed set {set_id!r} has a non-list 'cohorts'")
        window = tuple(str(c) for c in explicit) if explicit is not None else cohorts
        sets[set_id] = SeedSet(id=set_id, cohorts=window, **seeds)

    if not sets:
        raise SeedSetError(f"{chosen} defines no seed sets")
    return sets


def _parse_entry(
    path: Path, where: str, entry: object, *, strict: bool = False
) -> tuple[str, dict[str, int], dict[str, object]]:
    """Validate one seed-set entry and return ``(id, seeds, entry)``.

    Args:
        path: The registry file, for error messages.
        where: Where the entry sits in the file, e.g. ``seed_sets[0]``.
        entry: The raw YAML value.
        strict: Require each seed to be a real ``int`` (``bool`` excluded) and name
            *where* in the error, rather than coercing. The cohort-keyed layout needs
            this so copies are compared as written, not as coerced.

    Returns:
        The set's id, its seeds keyed by field name, and the validated entry mapping.

    Raises:
        SeedSetError: If the entry is not a mapping, has no id, or lacks an integer seed.
    """
    if not isinstance(entry, dict):
        raise SeedSetError(f"{path}: {where} is not a mapping")
    set_id = entry.get("id")
    if not isinstance(set_id, str) or not set_id:
        raise SeedSetError(f"{path}: {where} has no 'id'")
    label = f"seed set {set_id!r}" + (f" ({where})" if strict else "")
    try:
        if strict:
            seeds = {name: entry[name] for name in _SEED_FIELDS}
            bad = [n for n, v in seeds.items() if not isinstance(v, int) or isinstance(v, bool)]
            if bad:
                raise TypeError(f"{', '.join(f'{n}={seeds[n]!r}' for n in bad)} is not an int")
        else:
            seeds = {name: int(entry[name]) for name in _SEED_FIELDS}
    except (KeyError, TypeError, ValueError) as exc:
        raise SeedSetError(
            f"{path}: {label} must define integer {', '.join(_SEED_FIELDS)}: {exc}"
        ) from exc
    return set_id, seeds, entry


def _load_cohort_keyed(path: Path, cohorts: dict[object, object]) -> dict[str, SeedSet]:
    """Build the sets from the cohort-keyed (v2) layout.

    Each cohort lists every set valid in it, with the seeds repeated; a set's
    ``cohorts`` are the keys listing it, in file order.

    Args:
        path: The registry file, for error messages.
        cohorts: The top-level ``cohorts`` mapping.

    Returns:
        Every set keyed by its id, in order of first appearance.

    Raises:
        SeedSetError: On a malformed cohort key or entry, a non-list cohort, a set
            listed twice in one cohort, copies with different seeds, or no sets.
    """
    seeds_by_id: dict[str, dict[str, int]] = {}
    first_seen: dict[str, str] = {}
    listed_in: dict[str, list[str]] = {}
    for raw_key, entries in cohorts.items():
        key = str(raw_key)
        if Cohort.parse(key) is None:
            raise SeedSetError(f"{path}: cohort key {key!r} is not of the form YYYY-MM-C0/C1")
        if not isinstance(entries, list):
            raise SeedSetError(f"{path}: cohorts.{key} must be a list of seed sets")
        seen_here: set[str] = set()
        for index, entry in enumerate(entries):
            set_id, seeds, _ = _parse_entry(path, f"cohorts.{key}[{index}]", entry, strict=True)
            if set_id in seen_here:
                raise SeedSetError(f"{path}: seed set {set_id!r} appears twice in cohort {key}")
            seen_here.add(set_id)
            if set_id not in seeds_by_id:
                seeds_by_id[set_id] = seeds
                first_seen[set_id] = key
                listed_in[set_id] = []
            elif seeds_by_id[set_id] != seeds:
                raise SeedSetError(
                    f"{path}: seed set {set_id!r} has different seeds in cohort"
                    f" {first_seen[set_id]} and cohort {key}"
                )
            listed_in[set_id].append(key)

    if not seeds_by_id:
        raise SeedSetError(f"{path} defines no seed sets")
    return {
        set_id: SeedSet(id=set_id, cohorts=tuple(listed_in[set_id]), **seeds)
        for set_id, seeds in seeds_by_id.items()
    }


def _unwrap(path: Path, raw: object) -> tuple[list[object], str | None]:
    """Return ``(seed-set entries, publication cohort)`` from either registry shape.

    The current upstream layout is the top-level ``cohorts`` mapping, read by
    ``_load_cohort_keyed``; this handles the older set-first shapes. Those nest
    everything under a ``cohort:`` mapping that also carries the ``cohort-id``
    §4.6 counts from. The older flat ``seed_sets:`` form is still
    accepted so an operator can point ``--seed-sets`` at a file predating that
    change; such a file simply declares no cohort, and the adoption test stands down.
    """
    if not isinstance(raw, dict):
        raise SeedSetError(f"{path} must be a mapping")
    cohort = raw.get("cohort")
    if isinstance(cohort, dict):
        entries = cohort.get("seed_sets")
        published = cohort.get("cohort-id")
        if not isinstance(entries, list):
            raise SeedSetError(f"{path}: cohort.seed_sets must be a list")
        return entries, str(published) if published is not None else None
    entries = raw.get("seed_sets")
    if not isinstance(entries, list):
        raise SeedSetError(
            f"{path} must define a top-level cohorts mapping, cohort.seed_sets "
            "or a top-level seed_sets list"
        )
    return entries, None


def _env_path() -> Path | None:
    """The seed-set file named by the environment, if any."""
    value = os.environ.get(SEED_SETS_ENV_VAR)
    return Path(value) if value else None
