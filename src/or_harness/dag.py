"""Critical Path Method (CPM) scheduler for multi-agent workflow DAGs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Set

from .models import WorkflowDAG


@dataclass(frozen=True)
class NodeSchedule:
    """CPM timing metrics for a single DAG node."""

    node_id: str
    duration: float
    earliest_start: float
    earliest_finish: float
    latest_start: float
    latest_finish: float
    total_slack: float
    is_critical: bool


@dataclass(frozen=True)
class CPMSchedule:
    """Complete Critical Path Method schedule for a workflow DAG."""

    makespan: float
    topological_order: List[str]
    parallel_levels: List[List[str]]
    node_schedules: Dict[str, NodeSchedule]
    critical_path: List[str]


def topological_sort(dag: WorkflowDAG) -> List[str]:
    """Kahn's algorithm for topological ordering with cycle detection."""
    in_degree: Dict[str, int] = {nid: 0 for nid in dag.nodes}
    children: Dict[str, List[str]] = {nid: [] for nid in dag.nodes}

    for nid, node in dag.nodes.items():
        for dep in node.dependencies:
            children[dep].append(nid)
            in_degree[nid] += 1

    queue = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
    order: List[str] = []

    while queue:
        curr = queue.popleft()
        order.append(curr)
        for nxt in sorted(children[curr]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(dag.nodes):
        raise ValueError(f"Workflow '{dag.workflow_id}' contains a dependency cycle.")

    return order


def compute_cpm_schedule(
    dag: WorkflowDAG,
    durations: Dict[str, float],
    slack_epsilon: float = 1e-6,
) -> CPMSchedule:
    """Compute CPM forward/backward passes, total slack, and critical path."""
    order = topological_sort(dag)
    children: Dict[str, List[str]] = {nid: [] for nid in dag.nodes}
    for nid, node in dag.nodes.items():
        for dep in node.dependencies:
            children[dep].append(nid)

    # Forward pass: Earliest Start (ES) and Earliest Finish (EF)
    es: Dict[str, float] = {}
    ef: Dict[str, float] = {}
    level_of: Dict[str, int] = {}

    for nid in order:
        deps = dag.nodes[nid].dependencies
        es[nid] = max((ef[d] for d in deps), default=0.0)
        ef[nid] = es[nid] + durations[nid]
        level_of[nid] = max((level_of[d] + 1 for d in deps), default=0)

    makespan = max(ef.values(), default=0.0)

    # Backward pass: Latest Finish (LF) and Latest Start (LS)
    ls: Dict[str, float] = {}
    lf: Dict[str, float] = {}

    for nid in reversed(order):
        ch = children[nid]
        lf[nid] = min((ls[c] for c in ch), default=makespan)
        ls[nid] = lf[nid] - durations[nid]

    node_schedules: Dict[str, NodeSchedule] = {}
    critical_nodes: Set[str] = set()

    for nid in order:
        slack = max(0.0, ls[nid] - es[nid])
        is_crit = slack <= slack_epsilon
        if is_crit:
            critical_nodes.add(nid)
        node_schedules[nid] = NodeSchedule(
            node_id=nid,
            duration=durations[nid],
            earliest_start=es[nid],
            earliest_finish=ef[nid],
            latest_start=ls[nid],
            latest_finish=lf[nid],
            total_slack=slack,
            is_critical=is_crit,
        )

    # Group into parallel execution levels
    max_level = max(level_of.values(), default=0)
    parallel_levels: List[List[str]] = [[] for _ in range(max_level + 1)]
    for nid in order:
        parallel_levels[level_of[nid]].append(nid)

    critical_path = [nid for nid in order if nid in critical_nodes]

    return CPMSchedule(
        makespan=makespan,
        topological_order=order,
        parallel_levels=parallel_levels,
        node_schedules=node_schedules,
        critical_path=critical_path,
    )
