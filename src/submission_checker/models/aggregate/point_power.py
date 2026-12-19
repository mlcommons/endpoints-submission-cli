"""Per-point power normalisation — §4.5.3 and its three §9.1 rows.

Provisioned power is a property of the system (``system_power.json``); what varies
per point is how much of it the point *engages*, counted from the workers its own
``system_desc.json`` declares in ``serving_roles`` (§8.2). Three §9.1 rows follow:

- **Per-point node declaration** — a point's ``nodes_used`` names node sets that exist,
  stays within each set's provisioned ``N_s``, and, per node type, holds the
  ``Σ worker_count × accelerators_per_worker`` its workers engage.
- **Maximal engagement** — per node type, the accelerators left over are too few for
  another worker, ``A_provisioned_s − accelerators_used_s < A_worker_s``, or the point
  declares why not.
- **Per-point denominator** — ``system_tps_per_kw = system_tps / point_power_kw``.
"""

from __future__ import annotations

from math import ceil
from pathlib import Path

from pydantic import BaseModel, ConfigDict, PrivateAttr, model_validator

from ...messages import fragment
from ..file.point_config import DpShortfall, PointConfig
from ..file.system_power import PowerComputation, SetPower
from ..results import CheckResult, err, ok, warn
from .deployment import Deployment, NodeTypeWorkers

__all__ = ["PointPower"]

#: Relative tolerance for a stored ``system_tps_per_kw``. §4.5.2 reports it to one
#: decimal place, which this comfortably absorbs at any realistic magnitude.
_TPS_PER_KW_TOLERANCE = 0.01


class PointPower(BaseModel):
    """Validates one point's engagement and normalised throughput against §4.5.3."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _check_results: list[CheckResult] = PrivateAttr(default_factory=list)
    _nodes_by_set: dict[int, int] | None = PrivateAttr(default=None)

    config: PointConfig
    power: PowerComputation
    #: ``None`` where the point's description declares no deployment, or declares it
    #: wrongly (which §9.1's "Serving roles" row reports).
    deployment: Deployment | None
    #: The description declared ``serving_roles`` wrongly; §9.1's "Serving roles" row
    #: already rejects it, so engagement is not reported as merely undeclared.
    deployment_invalid: bool = False
    system_tps: float
    stored_tps_per_kw: float | None
    yaml_path: Path
    summary_path: Path

    def _sets_for(self, group: NodeTypeWorkers) -> list[SetPower]:
        """The node sets a group of workers runs on.

        A node type's workers run on the sets describing that node type; an older
        bundle's SUT-wide declaration is accounted against every set together.
        """
        if group.ensemble_id is None:
            return list(self.power.sets)
        return [s for s in self.power.sets if s.system_node_ensemble_id == group.ensemble_id]

    @property
    def _groups(self) -> tuple[NodeTypeWorkers, ...]:
        """The groups that host workers; a worker-less node type has nothing to check."""
        if self.deployment is None:
            return ()
        return tuple(g for g in self.deployment.groups if g.workers)

    def _shortfall_for(self, group: NodeTypeWorkers) -> DpShortfall | None:
        """The ``dp_shortfall`` entry for *group*.

        That is the entry naming its node type, or else a sole entry naming none.
        """
        declared = self.config.dp_shortfall
        if declared is None:
            return None
        entries = declared if isinstance(declared, list) else [declared]
        named = [e for e in entries if e.system_node_ensemble_id == group.ensemble_id]
        if named:
            return named[0]
        if len(entries) == 1 and entries[0].system_node_ensemble_id is None:
            return entries[0]
        return None

    @model_validator(mode="after")
    def _check_nodes_used(self) -> PointPower:
        """§9.1 "Per-point node declaration"."""
        declared = self.config.nodes_used
        if declared is None:
            self._nodes_by_set = {}
            return self

        problems: list[str] = []
        by_set: dict[int, int] = {}
        seen: set[int] = set()
        for entry in declared:
            ensemble = entry.system_node_ensemble_id
            if ensemble in seen:
                problems.append(
                    fragment("nodes-used", "system-node-ensemble-id", ensemble=ensemble)
                )
                continue
            seen.add(ensemble)
            matches = [s for s in self.power.sets if s.system_node_ensemble_id == ensemble]
            if len(matches) != 1:
                problems.append(
                    fragment(
                        "nodes-used",
                        "system-node-ensemble-id-2",
                        ensemble=ensemble,
                        matches_count=len(matches),
                    )
                )
                continue
            node_set = matches[0]
            if entry.nodes < 1 or entry.nodes > node_set.nodes_provisioned:
                problems.append(
                    fragment(
                        "nodes-used",
                        "system-node-ensemble-id-3",
                        ensemble=ensemble,
                        nodes=entry.nodes,
                        nodes_provisioned=node_set.nodes_provisioned,
                    )
                )
                continue
            by_set[node_set.node_set_id] = entry.nodes

        if not problems:
            problems.extend(self._capacity_problems(by_set))
        if problems:
            self._check_results.append(
                err("nodes-used", "fail", self.yaml_path, problems="; ".join(problems))
            )
            return self

        self._nodes_by_set = by_set
        summary = ", ".join(
            f"set {s.node_set_id}: {by_set.get(s.node_set_id, s.nodes_provisioned)}"
            f"/{s.nodes_provisioned}"
            for s in self.power.sets
        )
        self._check_results.append(ok("nodes-used", "pass", self.yaml_path, summary=summary))
        return self

    def _capacity_problems(self, by_set: dict[int, int]) -> list[str]:
        """The declared nodes must hold every accelerator each node type's workers engage.

        §4.5.3: for each node type, ``nodes_used`` is at least
        ``ceil(accelerators_used_s / accelerators_per_node_s)`` — fewer understates the
        deployment, which §4.5.3 calls a misrepresentation. Declaring more than needed
        only overstates the denominator, so it is a warning. An older bundle's SUT-wide
        declaration is checked against every set together.
        """
        problems: list[str] = []
        for group in self._groups:
            sets = self._sets_for(group)
            if not sets or any(s.accelerators_per_node is None for s in sets):
                continue
            engaged = {s.node_set_id: by_set.get(s.node_set_id, s.nodes_provisioned) for s in sets}
            capacity = sum(engaged[s.node_set_id] * (s.accelerators_per_node or 0) for s in sets)
            used = group.accelerators_used
            if capacity < used:
                problems.append(
                    fragment(
                        "nodes-used",
                        "capacity-short",
                        where=group.where,
                        capacity=capacity,
                        expression=group.expression,
                        used=used,
                    )
                )
                continue
            spare = [
                s
                for s in sets
                if engaged[s.node_set_id] > 0 and capacity - (s.accelerators_per_node or 0) >= used
            ]
            if not spare:
                continue
            if len(sets) == 1:
                detail = fragment(
                    "nodes-used",
                    "nodes-needed",
                    where=group.where,
                    used=used,
                    per_node=spare[0].accelerators_per_node,
                    needed=ceil(used / (spare[0].accelerators_per_node or 1)),
                )
            else:
                detail = fragment("nodes-used", "fewer-nodes", where=group.where, used=used)
            self._check_results.append(warn("nodes-used", "warn", self.yaml_path, detail=detail))
        return problems

    @model_validator(mode="after")
    def _check_maximal_engagement(self) -> PointPower:
        """§9.1 "Maximal engagement": per node type, no room for another worker."""
        label = f"Point {self.config.concurrency}"
        if self.deployment is None:
            if not self.deployment_invalid:
                self._check_results.append(
                    warn("maximal-engagement", "warn", self.yaml_path, label=label)
                )
            return self
        if self.deployment.disaggregated:
            self._check_results.append(
                warn("maximal-engagement", "warn-2", self.yaml_path, label=label)
            )
            return self
        for group in self._groups:
            self._check_group_engagement(label, group)
        return self

    def _check_group_engagement(self, label: str, group: NodeTypeWorkers) -> None:
        where = group.where
        sets = self._sets_for(group)
        if not sets:
            self._check_results.append(
                warn("maximal-engagement", "no-set", self.yaml_path, label=label, where=where)
            )
            return
        if any(s.accelerators_per_node is None for s in sets):
            self._check_results.append(
                warn("maximal-engagement", "warn-3", self.yaml_path, label=label, where=where)
            )
            return
        if any(w.worker_count < 1 or w.accelerators_per_worker < 1 for w in group.workers):
            # Only an older bundle's top-level fields reach here; serving_roles that are
            # not positive are rejected by §9.1's "Serving roles" row instead.
            self._check_results.append(
                err("maximal-engagement", "fail", self.yaml_path, label=label, where=where)
            )
            return

        a_prov = sum(s.nodes_provisioned * (s.accelerators_per_node or 0) for s in sets)
        used = group.accelerators_used
        spare = a_prov - used
        shortfall = self._shortfall_for(group)
        engagement = {
            "label": label,
            "where": where,
            "expression": group.expression,
            "used": used,
            "a_prov": a_prov,
        }

        if used > a_prov:
            self._check_results.append(
                err("maximal-engagement", "fail-2", self.yaml_path, **engagement)
            )
        elif spare < group.smallest_worker:
            if shortfall is not None:
                self._check_results.append(
                    warn("maximal-engagement", "shortfall-unneeded", self.yaml_path, **engagement)
                )
            else:
                self._check_results.append(
                    ok("maximal-engagement", "pass", self.yaml_path, spare=spare, **engagement)
                )
        elif shortfall is None:
            self._check_results.append(
                err(
                    "maximal-engagement",
                    "fail-3",
                    self.yaml_path,
                    spare=spare,
                    smallest=group.smallest_worker,
                    **engagement,
                )
            )
        elif not self._shortfall_matches(shortfall, group, used, a_prov):
            self._check_results.append(
                err(
                    "maximal-engagement",
                    "fail-4",
                    self.yaml_path,
                    label=label,
                    where=where,
                    declared=self._shortfall_declares(shortfall),
                    used=used,
                    a_prov=a_prov,
                )
            )
        else:
            self._check_results.append(
                warn(
                    "maximal-engagement",
                    "warn-5",
                    self.yaml_path,
                    label=label,
                    where=where,
                    used=used,
                    a_prov=a_prov,
                    reason=shortfall.reason,
                )
            )

    @staticmethod
    def _shortfall_matches(
        shortfall: DpShortfall, group: NodeTypeWorkers, used: int, a_prov: int
    ) -> bool:
        """A ``dp_shortfall`` must state the point's own figures.

        §8.3 asks for the accelerators engaged and provisioned. The older form, a
        ``DP`` actually run and the ``DP`` the formula gives, still matches a single role.
        """
        if shortfall.states_accelerators:
            return (
                shortfall.accelerators_engaged == used
                and shortfall.accelerators_provisioned == a_prov
            )
        if shortfall.dp_actual is not None and len(group.workers) == 1:
            worker = group.workers[0]
            return (
                shortfall.dp_actual == worker.worker_count
                and shortfall.dp_formula == a_prov // worker.accelerators_per_worker
            )
        return False

    @staticmethod
    def _shortfall_declares(shortfall: DpShortfall) -> str:
        if shortfall.states_accelerators:
            return fragment(
                "maximal-engagement",
                "declared-engaged",
                engaged=shortfall.accelerators_engaged,
                provisioned=shortfall.accelerators_provisioned,
            )
        if shortfall.dp_actual is not None:
            return fragment(
                "maximal-engagement",
                "declared-dp",
                dp_actual=shortfall.dp_actual,
                dp_formula=shortfall.dp_formula,
            )
        return fragment("maximal-engagement", "declared-nothing")

    @model_validator(mode="after")
    def _check_tps_per_kw(self) -> PointPower:
        """§9.1 "Per-point denominator": ``system_tps_per_kw = system_tps / point_power_kw``."""
        if self._nodes_by_set is None:
            return self  # an invalid nodes_used gives no denominator to check against
        kw = self.power.point_power_kw(self._nodes_by_set)
        if kw is None or kw <= 0:
            return self
        derived = self.system_tps / kw
        basis = "full provisioned power" if not self._nodes_by_set else "nodes_used"
        stored = self.stored_tps_per_kw
        if stored is not None:
            rel_err = abs(stored - derived) / max(abs(derived), 1e-9)
            if rel_err > _TPS_PER_KW_TOLERANCE:
                self._check_results.append(
                    err(
                        "metric-consistency-tps-per-kw",
                        "fail",
                        self.summary_path,
                        stored=stored,
                        kw=kw,
                        basis=basis,
                        derived=derived,
                        rel_err=rel_err,
                    )
                )
                return self
        self._check_results.append(
            ok(
                "metric-consistency-tps-per-kw",
                "pass",
                self.summary_path,
                derived=derived,
                system_tps=self.system_tps,
                kw=kw,
                basis=basis,
            )
        )
        return self
