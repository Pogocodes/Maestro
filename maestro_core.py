"""Maestro core-logic prototype (Semester VII).

Scope: task graph (DAG), capability matching, blackboard with delta sync,
and failure diagnosis/recovery. Agents are SIMULATED (no LLM calls); the
purpose is to verify the orchestration logic before LLM integration.
"""
from __future__ import annotations
from collections import deque, defaultdict
from dataclasses import dataclass, field
from enum import Enum


class Status(Enum):
    CREATED = "CREATED"
    READY = "READY"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ESCALATED = "ESCALATED"


@dataclass
class Task:
    task_id: str
    description: str
    required_capabilities: list
    dependencies: list = field(default_factory=list)
    status: Status = Status.CREATED
    assigned_agent: str | None = None
    retry_count: int = 0
    error_history: list = field(default_factory=list)


class TaskGraph:
    """Directed acyclic graph of tasks; edges are dependencies."""

    def __init__(self):
        self.tasks: dict[str, Task] = {}

    def add(self, task: Task) -> None:
        self.tasks[task.task_id] = task

    def validate(self) -> None:
        for t in self.tasks.values():                      # missing dependencies
            for d in t.dependencies:
                if d not in self.tasks:
                    raise ValueError(f"{t.task_id} depends on unknown task {d}")
        indeg = {k: len(t.dependencies) for k, t in self.tasks.items()}
        queue = deque(k for k, n in indeg.items() if n == 0)
        seen = 0
        while queue:                                        # Kahn cycle check
            k = queue.popleft(); seen += 1
            for t in self.tasks.values():
                if k in t.dependencies:
                    indeg[t.task_id] -= 1
                    if indeg[t.task_id] == 0:
                        queue.append(t.task_id)
        if seen != len(self.tasks):
            raise ValueError("cycle detected in task graph")

    def levels(self) -> list[list[str]]:
        """Topological levels = groups of tasks that can run in parallel."""
        depth: dict[str, int] = {}
        def d(k):
            if k not in depth:
                deps = self.tasks[k].dependencies
                depth[k] = 0 if not deps else 1 + max(d(x) for x in deps)
            return depth[k]
        groups = defaultdict(list)
        for k in self.tasks:
            groups[d(k)].append(k)
        return [groups[i] for i in sorted(groups)]

    def ready(self) -> list[Task]:
        return [t for t in self.tasks.values()
                if t.status in (Status.CREATED, Status.READY)
                and all(self.tasks[d].status == Status.COMPLETED for d in t.dependencies)]

    def reset(self, task_id: str) -> None:
        t = self.tasks[task_id]
        t.status, t.assigned_agent = Status.CREATED, None


# ----------------------------------------------------------------------------
# Capability matching (MetaOrch-inspired heuristic; weights are illustrative)
# ----------------------------------------------------------------------------
W_COMPLETENESS, W_RELEVANCE, W_CONFIDENCE = 0.4, 0.4, 0.2


@dataclass
class AgentProfile:
    name: str
    skills: dict                                   # capability -> proficiency in [0, 1]
    history: deque = field(default_factory=lambda: deque(maxlen=10))
    load: float = 0.0                              # 0 = idle, 1 = saturated

    def success_rate(self) -> float:
        # Laplace-smoothed success rate over the last 10 outcomes (prior = 0.5)
        return (sum(self.history) + 1) / (len(self.history) + 2)


def score(profile: AgentProfile, task: Task):
    req = set(task.required_capabilities)
    completeness = sum(profile.skills.get(c, 0.0) for c in req) / len(req)
    relevance = len(req & set(profile.skills)) / len(req | set(profile.skills))
    confidence = profile.success_rate() * (1.0 - profile.load)
    total = (W_COMPLETENESS * completeness + W_RELEVANCE * relevance
             + W_CONFIDENCE * confidence)
    return total, (completeness, relevance, confidence)


def rank_agents(profiles, task, exclude=()):
    ranked = [(score(p, task), p) for p in profiles if p.name not in exclude]
    return sorted(ranked, key=lambda x: x[0][0], reverse=True)


# ----------------------------------------------------------------------------
# Shared workspace (blackboard) with delta synchronisation and gap check
# ----------------------------------------------------------------------------
class Blackboard:
    def __init__(self):
        self.state: dict = {}
        self.version = 0
        self._log: list[tuple[int, str]] = []
        self.items_sent_delta = 0
        self.items_sent_full = 0

    def write(self, delta: dict) -> None:
        for k, v in delta.items():
            self.state[k] = v
            self.version += 1
            self._log.append((self.version, k))

    def delta_since(self, version: int) -> dict:
        keys = {k for v, k in self._log if v > version}
        self.items_sent_delta += len(keys)
        self.items_sent_full += len(self.state)       # what a full broadcast would cost
        return {k: self.state[k] for k in keys}

    def gap(self, local: dict) -> float:
        """Normalised divergence between an agent's local view and the blackboard."""
        keys = set(self.state) | set(local)
        if not keys:
            return 0.0
        return sum(1 for k in keys if local.get(k) != self.state.get(k)) / len(keys)


# ----------------------------------------------------------------------------
# Orchestrator: dispatch, validate, diagnose, recover
# ----------------------------------------------------------------------------
MAX_RETRIES = 2


class Orchestrator:
    def __init__(self, graph: TaskGraph, profiles: list, faults: dict | None = None,
                 verbose: bool = True):
        self.graph = graph
        self.profiles = {p.name: p for p in profiles}
        self.faults = {k: list(v) for k, v in (faults or {}).items()}
        self.board = Blackboard()
        self.local = {p.name: {} for p in profiles}
        self.seen = {p.name: 0 for p in profiles}
        self.excluded: dict[str, set] = defaultdict(set)
        self.waves = self.dispatches = self.retries = self.reassigns = self.replans = 0
        self.verbose = verbose

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # -- main loop ------------------------------------------------------------
    def run(self) -> bool:
        self.graph.validate()
        while True:
            ready = self.graph.ready()
            if not ready:
                break
            self.waves += 1
            self.log(f"[wave {self.waves}] ready in parallel: {', '.join(t.task_id for t in ready)}")
            for t in ready:
                still_ready = t in self.graph.ready()      # an earlier replan may have reset inputs
                if still_ready:
                    self._dispatch(t)
        return all(t.status == Status.COMPLETED for t in self.graph.tasks.values())

    def _dispatch(self, task: Task) -> None:
        (total, (c, r, conf)), agent = rank_agents(
            self.profiles.values(), task, self.excluded[task.task_id])[0]
        task.assigned_agent, task.status = agent.name, Status.RUNNING
        self.dispatches += 1
        gap = self.board.gap(self.local[agent.name])
        delta = self.board.delta_since(self.seen[agent.name])
        self.local[agent.name].update(delta)
        self.seen[agent.name] = self.board.version
        self.log(f"  {task.task_id:<4}{task.description:<22}-> {agent.name:<16}"
                 f"score={total:.2f} (C={c:.2f} R={r:.2f} Conf={conf:.2f})  "
                 f"gap={gap:.2f} sync=+{len(delta)}")
        error = self.faults.get(task.task_id, []).pop(0) if self.faults.get(task.task_id) else None
        if error is None:                                    # validation passed
            task.status = Status.COMPLETED
            agent.history.append(1)
            self.board.write({f"{task.task_id}.artifact": f"{task.description} by {agent.name}"})
        else:
            task.status = Status.FAILED
            task.error_history.append(error)
            self._recover(task, agent, error)

    # -- diagnosis and recovery ----------------------------------------------
    def _downstream(self, task_id: str) -> set:
        out, frontier = set(), {task_id}
        while frontier:
            nxt = {t.task_id for t in self.graph.tasks.values()
                   if set(t.dependencies) & frontier and t.task_id not in out}
            out |= nxt
            frontier = nxt
        return out

    def _recover(self, task: Task, agent: AgentProfile, error: str) -> None:
        kind, _, arg = error.partition(":")
        if kind in ("coding_error", "capability_mismatch"):
            agent.history.append(0)                          # failure attributable to the agent
        if kind == "coding_error" and task.retry_count < MAX_RETRIES:
            task.retry_count += 1
            self.retries += 1
            self.graph.reset(task.task_id)
            self.log(f"      FAIL {error} -> diagnosis: coding error -> RETRY ({task.retry_count}/{MAX_RETRIES})")
        elif kind in ("capability_mismatch", "coding_error"):
            self.excluded[task.task_id].add(agent.name)
            self.reassigns += 1
            self.graph.reset(task.task_id)
            self.log(f"      FAIL {error} -> diagnosis: capability mismatch -> REASSIGN (exclude {agent.name})")
        elif kind == "dependency_mismatch":
            stale = {arg} | self._downstream(arg)
            rerun = sorted((t for t in stale if self.graph.tasks[t].status in
                            (Status.COMPLETED, Status.FAILED)), key=lambda x: int(x[1:]))
            for tid in stale:
                self.graph.reset(tid)
                self.board.write({f"{tid}.artifact": "STALE"})
            self.replans += 1
            self.log(f"      FAIL {error} -> diagnosis: upstream mismatch -> REPLAN, re-run {rerun}")
        else:
            task.status = Status.ESCALATED
            self.log(f"      FAIL {error} -> ESCALATE to human review")


# ----------------------------------------------------------------------------
# Demo scenario: "Build a student management application"
# ----------------------------------------------------------------------------
def build_demo_graph() -> TaskGraph:
    g = TaskGraph()
    spec = [
        ("T1", "requirements", ["analysis"], []),
        ("T2", "db_schema", ["database"], ["T1"]),
        ("T3", "api_spec", ["api_design"], ["T1"]),
        ("T4", "ui_spec", ["frontend_design"], ["T1"]),
        ("T5", "auth_design", ["security"], ["T1"]),
        ("T6", "backend_impl", ["python_backend"], ["T2", "T3", "T5"]),
        ("T7", "frontend_impl", ["frontend"], ["T3", "T4"]),
        ("T8", "integration", ["integration"], ["T6", "T7"]),
        ("T9", "testing", ["testing"], ["T8"]),
        ("T10", "documentation", ["documentation"], ["T8"]),
        ("T11", "deployment", ["devops"], ["T9", "T10"]),
    ]
    for tid, desc, caps, deps in spec:
        g.add(Task(tid, desc, caps, deps))
    return g


def build_demo_profiles() -> list:
    return [
        AgentProfile("planner", {"analysis": .95, "planning": .90}),
        AgentProfile("db_agent", {"database": .95, "sql": .90}),
        AgentProfile("api_agent", {"api_design": .90, "python_backend": .60}),
        AgentProfile("ui_agent", {"frontend_design": .90, "frontend": .90}),
        AgentProfile("security_agent", {"security": .95, "auth": .90}),
        AgentProfile("coder", {"python_backend": .95, "frontend": .60, "integration": .85}),
        AgentProfile("tester", {"testing": .95, "python_backend": .40}),
        AgentProfile("doc_agent", {"documentation": .95}),
        AgentProfile("devops_agent", {"devops": .90, "deployment": .90}),
    ]


DEMO_FAULTS = {
    "T6": ["dependency_mismatch:T3"],   # API field does not match schema -> replan
    "T7": ["capability_mismatch"],      # first frontend attempt fails -> reassign
    "T9": ["coding_error"],             # flaky generated test -> retry
}


def main() -> None:
    graph = build_demo_graph()
    print("Task graph levels (parallel groups):")
    for i, lvl in enumerate(graph.levels()):
        print(f"  L{i}: {lvl}")
    print()
    orch = Orchestrator(graph, build_demo_profiles(), DEMO_FAULTS)
    ok = orch.run()
    print()
    print(f"RESULT  completed={ok}  tasks={len(graph.tasks)}  dispatches={orch.dispatches}  "
          f"waves={orch.waves}")
    print(f"        retries={orch.retries}  reassigns={orch.reassigns}  replans={orch.replans}")
    print(f"        state items sent: delta-sync={orch.board.items_sent_delta}  "
          f"full-broadcast-equivalent={orch.board.items_sent_full}")


if __name__ == "__main__":
    main()
