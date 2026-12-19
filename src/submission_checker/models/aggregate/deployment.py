"""A point's serving deployment: §8.2's ``serving_roles``, read for §4.5.3's accounting.

§8.2 declares, inside each ``node_types`` entry, the model workers that node type hosts,
keyed by serving role: ``aggregated``, or ``prefill`` and ``decode``. Each role gives a
``worker_count`` and ``accelerators_per_worker``, and §4.5.3 counts the accelerators a
node type engages as ``Σ worker_count × accelerators_per_worker`` — never as a product of
parallelism degrees, which overlap under DEP and would overstate it.

Older bundles carry one SUT-wide ``tensor_parallel`` / ``pipeline_parallel`` /
``expert_parallel`` / ``data_parallel`` at the top level, or in the structured
``config_summary`` object. Those are still read, as a single aggregated role of
``data_parallel`` workers of ``TP × PP × EP`` accelerators accounted against the whole
SUT, which is exactly the arithmetic §4.5.3 used before ``serving_roles``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

from ...messages import fragment

__all__ = [
    "AGGREGATED_ROLES",
    "DISAGGREGATED_ROLES",
    "Deployment",
    "NodeTypeWorkers",
    "Workers",
    "read_deployment",
]

#: §8.2's roles for a worker that serves both phases.
AGGREGATED_ROLES = frozenset({"aggregated"})
#: §8.2's roles for a disaggregated deployment; a SUT declaring one declares both.
DISAGGREGATED_ROLES = frozenset({"prefill", "decode"})

#: Per-role disclosure fields (§8.2). Not used for accounting, but each must be a
#: positive whole number where it is given.
_ROLE_PARALLELISM_FIELDS = (
    "tensor_parallel",
    "pipeline_parallel",
    "expert_parallel",
    "context_parallel",
    "data_parallel",
)

#: The retired SUT-wide parallelism fields still read from older bundles.
_LEGACY_PARALLELISM_FIELDS = (
    "tensor_parallel",
    "pipeline_parallel",
    "expert_parallel",
    "data_parallel",
)


@dataclass(frozen=True)
class Workers:
    """The workers of one serving role on one node type (§8.2)."""

    role: str
    worker_count: int
    accelerators_per_worker: int

    @property
    def accelerators(self) -> int:
        """``worker_count × accelerators_per_worker``."""
        return self.worker_count * self.accelerators_per_worker


@dataclass(frozen=True)
class NodeTypeWorkers:
    """The workers one node type hosts at a point, or the whole SUT's for an older bundle.

    ``ensemble_id`` is the node type's ``system_node_ensemble_id``. It is ``None`` where
    the deployment was declared SUT-wide by the retired top-level fields, and is then
    accounted against every node set together.
    """

    ensemble_id: int | None
    workers: tuple[Workers, ...]

    @property
    def accelerators_used(self) -> int:
        """§4.5.3's ``accelerators_used_s``: Σ ``worker_count × accelerators_per_worker``."""
        return sum(w.accelerators for w in self.workers)

    @property
    def smallest_worker(self) -> int:
        """§4.5.3's ``A_worker_s``: the smallest ``accelerators_per_worker`` among the roles."""
        return min(w.accelerators_per_worker for w in self.workers)

    @property
    def where(self) -> str:
        """How messages name this group."""
        return "the SUT" if self.ensemble_id is None else f"node type {self.ensemble_id}"

    @property
    def expression(self) -> str:
        """The accounting as written in §8.2.1's example, e.g. ``2 × 1 + 35 × 2``."""
        return " + ".join(f"{w.worker_count} × {w.accelerators_per_worker}" for w in self.workers)


@dataclass(frozen=True)
class Deployment:
    """A point's serving deployment, by node type.

    Attributes:
        groups: One entry per node type that hosts workers, or one SUT-wide entry for an
            older bundle.
        legacy: Read from the retired top-level parallelism fields, not ``serving_roles``.
        disaggregated: Only meaningful with ``legacy``: the bundle flags disaggregated
            serving but, having no ``serving_roles``, cannot say how many prefill and
            decode workers run. ``groups`` is then empty.
    """

    groups: tuple[NodeTypeWorkers, ...]
    legacy: bool = False
    disaggregated: bool = False

    @property
    def summary(self) -> str:
        """One line per node type, for the passing ``serving-roles`` message."""
        return "; ".join(
            f"{g.where}: "
            + ", ".join(
                f"{w.role} {w.worker_count} × {w.accelerators_per_worker}" for w in g.workers
            )
            for g in self.groups
            if g.workers
        )


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _node_accelerators(node: Mapping[str, object]) -> int | None:
    """Accelerators per node from §8.2's ``accelerator_info``, or None if not stated."""
    infos = node.get("accelerator_info")
    if not isinstance(infos, list) or not infos:
        flat = node.get("accelerators_per_node")  # v0.7's flat node fields
        return flat if _positive_int(flat) else None  # type: ignore[return-value]
    counts = [i.get("accelerators_per_node") for i in infos if isinstance(i, dict)]
    if not counts or not all(_positive_int(c) for c in counts):
        return None
    return sum(counts)  # type: ignore[arg-type]


def _read_roles(
    index: int, node: Mapping[str, object], problems: list[str]
) -> NodeTypeWorkers | None:
    """One node type's ``serving_roles``, appending what is wrong with it to *problems*."""
    ensemble = node.get("system_node_ensemble_id", index)
    if isinstance(ensemble, str) and ensemble.strip().isdigit():
        ensemble = int(ensemble)
    if not isinstance(ensemble, int) or isinstance(ensemble, bool):
        ensemble = index
    where = f"node type {ensemble}"

    roles = node.get("serving_roles")
    if roles is None:
        problems.append(fragment("serving-roles", "missing", where=where))
        return None
    if not isinstance(roles, dict):
        problems.append(fragment("serving-roles", "not-object", where=where))
        return None

    workers: list[Workers] = []
    for role, spec in roles.items():
        if role not in AGGREGATED_ROLES | DISAGGREGATED_ROLES:
            problems.append(fragment("serving-roles", "unknown-role", where=where, role=role))
            continue
        if not isinstance(spec, dict):
            problems.append(fragment("serving-roles", "role-not-object", where=where, role=role))
            continue
        count, size = spec.get("worker_count"), spec.get("accelerators_per_worker")
        bad = [
            name
            for name, value in (("worker_count", count), ("accelerators_per_worker", size))
            if not _positive_int(value)
        ] + [
            name
            for name in _ROLE_PARALLELISM_FIELDS
            if spec.get(name) is not None and not _positive_int(spec.get(name))
        ]
        if bad:
            problems.append(
                fragment(
                    "serving-roles", "not-positive", where=where, role=role, fields=", ".join(bad)
                )
            )
            continue
        workers.append(Workers(role, count, size))  # type: ignore[arg-type]

    group = NodeTypeWorkers(ensemble, tuple(workers))
    per_node, nodes = _node_accelerators(node), node.get("number_of_nodes")
    if workers and per_node is not None and _positive_int(nodes):
        held = per_node * nodes  # type: ignore[operator]
        if group.accelerators_used > held:
            problems.append(
                fragment(
                    "serving-roles",
                    "over-hardware",
                    where=where,
                    expression=group.expression,
                    used=group.accelerators_used,
                    nodes=nodes,
                    per_node=per_node,
                    held=held,
                )
            )
    return group


def _read_legacy(data: Mapping[str, object]) -> Deployment | None:
    """The retired SUT-wide placement: top-level fields, then ``config_summary``."""
    summary = data.get("config_summary")
    summary = summary if isinstance(summary, dict) else {}
    values: dict[str, int] = {}
    for name in _LEGACY_PARALLELISM_FIELDS:
        value = data.get(name, summary.get(name))
        if isinstance(value, int) and not isinstance(value, bool):
            values[name] = value
    if not values:
        return None
    # The retired definition: "Indicates whether the system is disaggregated
    # (disaggregated > 1)", while bundles also write a bool; either "yes" counts.
    flag = data.get("disaggregated", summary.get("disaggregated"))
    if flag is True or (isinstance(flag, int) and not isinstance(flag, bool) and flag > 1):
        return Deployment(groups=(), legacy=True, disaggregated=True)
    # A field left out is 1: "TP=1 means no partitioning", and likewise for the others.
    replica = prod(values.get(n, 1) for n in _LEGACY_PARALLELISM_FIELDS if n != "data_parallel")
    workers = Workers("aggregated", values.get("data_parallel", 1), replica)
    return Deployment(groups=(NodeTypeWorkers(None, (workers,)),), legacy=True)


def read_deployment(data: Mapping[str, object]) -> tuple[Deployment | None, list[str]]:
    """Read a point's deployment from its parsed ``system_desc.json``.

    Returns the deployment, or ``None`` where the description declares none or
    declares it wrongly, and the §9.1 "Serving roles" problems found, as message
    fragments. Once any node type declares ``serving_roles`` (null counts as absent),
    every node type must, and the retired top-level fields are no longer read.
    """
    raw = data.get("node_types")
    node_types = [n for n in raw if isinstance(n, dict)] if isinstance(raw, list) else []
    if all(n.get("serving_roles") is None for n in node_types):
        return _read_legacy(data), []

    problems: list[str] = []
    groups = [g for i, n in enumerate(node_types) if (g := _read_roles(i, n, problems))]

    declared = {w.role for g in groups for w in g.workers}
    if declared & AGGREGATED_ROLES and declared & DISAGGREGATED_ROLES:
        problems.append(fragment("serving-roles", "mixed"))
    elif declared & DISAGGREGATED_ROLES and not declared >= DISAGGREGATED_ROLES:
        missing = sorted(DISAGGREGATED_ROLES - declared)[0]
        present = sorted(declared & DISAGGREGATED_ROLES)[0]
        problems.append(fragment("serving-roles", "half-split", present=present, missing=missing))
    elif not declared and not problems:
        problems.append(fragment("serving-roles", "no-workers"))

    if problems:
        return None, problems
    return Deployment(groups=tuple(groups)), []
