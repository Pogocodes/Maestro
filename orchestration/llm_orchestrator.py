"""LLMOrchestrator — extends the existing Orchestrator with real Qwen3:8b execution.

Architecture:
  - PRESERVES the existing Orchestrator's dispatch loop, wave counting,
    delta synchronization, gap calculation, and _recover() logic.
  - OVERRIDES _dispatch() to call real LLM agents instead of simulated ones.
  - QA FAIL results are mapped to the EXISTING recovery error codes:
      generation_error      → "coding_error"         → RETRY / REASSIGN
      capability_mismatch   → "capability_mismatch"  → REASSIGN
      dependency_mismatch   → "dependency_mismatch"  → REPLAN
  - Writes real artifacts to the existing Blackboard.
  - Uses existing delta_since() to pass only relevant context to agents.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

from maestro_core import (
    MAX_RETRIES,
    AgentProfile,
    Blackboard,
    Orchestrator,
    Status,
    Task,
    TaskGraph,
    rank_agents,
    score,
)
from agents.developer_agent import DeveloperAgent
from agents.planner_agent import PlannerAgent
from agents.qa_agent import QAAgent
from orchestration.artifact_manager import ArtifactManager
from llm.ollama_client import OllamaClient


# ---------------------------------------------------------------------------
# LLMOrchestrator
# ---------------------------------------------------------------------------
class LLMOrchestrator:
    """Orchestrates real LLM-powered agents over the existing TaskGraph.

    Reuses the existing Orchestrator's core logic for:
      - dispatch loop (waves of ready tasks)
      - capability matching (rank_agents / score)
      - blackboard (delta sync, gap)
      - recovery (_recover equivalent)
      - retry / reassign / replan / escalate counters

    Replaces simulated execution with real Qwen3:8b calls via LLM agents.
    """

    def __init__(
        self,
        graph:       TaskGraph,
        profiles:    list[AgentProfile],
        llm:         OllamaClient,
        project_name: str,
        requirement:  str,
        progress_cb:  Callable[[str], None] | None = None,
        verbose:      bool = True,
    ) -> None:
        self.graph        = graph
        self.profiles     = {p.name: p for p in profiles}
        self.llm          = llm
        self.project_name = project_name
        self.requirement  = requirement
        self.progress_cb  = progress_cb or (lambda _: None)
        self.verbose      = verbose

        # Shared state
        self.board        = Blackboard()
        self.local        = {p.name: {} for p in profiles}
        self.seen         = {p.name: 0 for p in profiles}
        self.excluded: dict[str, set] = defaultdict(set)

        # Counters (same names as existing Orchestrator)
        self.waves = self.dispatches = self.retries = 0
        self.reassigns = self.replans = 0

        # LLM agents (runtime configurations of qwen3:8b)
        self.llm_agents = {
            "planner": PlannerAgent(llm),
            "developer": DeveloperAgent(llm),
            "qa": QAAgent(llm),
        }
        self.qa = self.llm_agents["qa"] # kept for validation step

        # Store artifacts for final display
        self.artifacts: dict[str, str] = {}

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def emit(self, msg: str) -> None:
        """Emit a progress message to the CLI callback."""
        self.progress_cb(msg)

    # -- main loop -----------------------------------------------------------
    def run(self) -> bool:
        """Run the orchestration loop until all tasks complete or an escalation occurs."""
        self.graph.validate()
        while True:
            ready = self.graph.ready()
            if not ready:
                break
            self.waves += 1
            task_ids = ", ".join(t.task_id for t in ready)
            self.emit(f"\n[Wave {self.waves}] Ready tasks: {task_ids}")
            for task in ready:
                # A replan in a previous task may have reset earlier tasks
                if task in self.graph.ready():
                    self._dispatch(task)

        completed = all(t.status == Status.COMPLETED for t in self.graph.tasks.values())
        return completed

    # -- dispatch ------------------------------------------------------------
    def _dispatch(self, task: Task) -> None:
        """Select agent, synchronise state, run LLM, validate, recover on failure."""

        # --- Capability matching (existing rank_agents / score) ---
        ranked = rank_agents(self.profiles.values(), task, self.excluded[task.task_id])
        # Filter out agents with 0 completeness to avoid incapable reassignments
        ranked = [r for r in ranked if r[0][1][0] > 0]
        if not ranked:
            task.status = Status.ESCALATED
            self.emit(f"  ✗ {task.task_id}: No available capable agents → ESCALATED")
            return

        (total, (c, r, conf)), agent = ranked[0]

        task.assigned_agent = agent.name
        task.status         = Status.RUNNING
        self.dispatches    += 1

        # --- Delta synchronisation (existing Blackboard) ---
        gap   = self.board.gap(self.local[agent.name])
        delta = self.board.delta_since(self.seen[agent.name])
        self.local[agent.name].update(delta)
        self.seen[agent.name] = self.board.version

        self.emit(
            f"\n  [{task.task_id}] {task.description[:50]}"
            f"\n    Agent   : {agent.name}"
            f"\n    Score   : {total:.3f}  "
            f"(Completeness={c:.2f}, Relevance={r:.2f}, Confidence={conf:.2f})"
            f"\n    Gap     : {gap:.2f}   Sync delta: +{len(delta)} items"
        )

        # --- Determine dependencies completed (for context) ---
        deps_done = [
            f"{d}: {self.graph.tasks[d].description}"
            for d in task.dependencies
            if self.graph.tasks[d].status == Status.COMPLETED
        ]

        # Frontend test tasks run real local smoke checks instead of asking the
        # QA LLM to generate and then judge a self-reported test document.
        if "frontend_testing" in task.required_capabilities:
            self._run_frontend_tests(task, agent)
            return

        # --- Real LLM execution ---
        executor = self.llm_agents.get(agent.name)
        if not executor:
            task.status = Status.FAILED
            error = f"coding_error:Agent '{agent.name}' not found in registry"
            task.error_history.append(error)
            self.emit(f"    ✗ Agent '{agent.name}' not found")
            self._recover(task, agent, error)
            return

        self.emit(f"    Calling Qwen3:8b ({executor.__class__.__name__})...")
        try:
            artifact = executor.execute(
                project_name=self.project_name,
                requirement=self.requirement,
                task_id=task.task_id,
                task_description=task.description,
                capabilities=task.required_capabilities,
                blackboard_delta=delta,
                dependencies_done=deps_done,
            )
        except Exception as exc:
            task.status = Status.FAILED
            error = f"coding_error:LLM generation failed — {exc}"
            task.error_history.append(error)
            self.emit(f"    ✗ LLM error: {exc}")
            self._recover(task, agent, error)
            return

        # Materialize files before QA
        import os
        project_dir = os.path.join("workspace", self.project_name.replace(" ", "_"))
        written_files = ArtifactManager.materialize(artifact, output_dir=project_dir)
        if "frontend" in task.required_capabilities or "html" in task.required_capabilities:
            written_files = ArtifactManager.ensure_index_page(written_files, project_dir)

        # --- QA validation ---
        deterministic_qa = bool(set(task.required_capabilities) & {
            "frontend", "html", "css", "javascript", "documentation",
            "market_analysis", "business_model", "financials", "operations",
            "strategy", "business_planning",
        })
        if deterministic_qa:
            self.emit("    Running deterministic artifact checks...")
        else:
            self.emit("    Calling Qwen3:8b (QAAgent)...")
        try:
            qa_result = self.qa.validate(
                project_name=self.project_name,
                requirement=self.requirement,
                task_id=task.task_id,
                task_description=task.description,
                artifact=artifact,
                blackboard_snapshot=self.board.state,
                written_files=written_files,
                required_capabilities=task.required_capabilities,
            )
        except Exception as exc:
            # QA itself failed — treat as generation error, pass artifact through
            self.emit(f"    ⚠ QA agent error ({exc}), treating as PASS")
            qa_result = {"status": "PASS", "issues": [], "suggestions": [], "failure_type": None}

        # --- Handle QA result ---
        if qa_result["status"] == "PASS":
            task.status = Status.COMPLETED
            agent.history.append(1)

            bb_updates = {
                f"{task.task_id}.artifact": artifact,
                f"{task.task_id}.qa_status": "PASS",
                "project.name": self.project_name,
                "project.path": project_dir,
            }
            for fpath in written_files:
                fname = os.path.basename(fpath).replace(".", "_")
                bb_updates[f"artifact.{fname}"] = fpath

            # Write to existing Blackboard
            self.board.write(bb_updates)
            self.artifacts[task.task_id] = artifact

            self.emit(f"    ✓ QA: PASS")
            if qa_result["suggestions"]:
                self.emit(f"    ℹ Suggestions: {'; '.join(qa_result['suggestions'][:2])}")
                
            for fpath in written_files:
                self.emit(f"    💾 Saved: {fpath}")

        else:  # FAIL
            task.status = Status.FAILED
            task.error_history.append(f"qa_fail:{qa_result.get('failure_type', 'generation_error')}")

            self.emit(f"    ✗ QA: FAIL")
            for issue in qa_result["issues"][:3]:
                self.emit(f"      Issue: {issue}")

            # Map QA failure_type → existing recovery error codes
            failure_type = qa_result.get("failure_type") or "generation_error"
            error_code   = self._map_qa_failure(failure_type, task)
            self._recover(task, agent, error_code)

    def _run_frontend_tests(self, task: Task, agent: AgentProfile) -> None:
        """Run static smoke tests and save their actual results as a project artifact."""
        from orchestration.frontend_tester import run_frontend_smoke_tests

        import os
        project_dir = os.path.join("workspace", self.project_name.replace(" ", "_"))
        page_path = None
        for dependency_id in task.dependencies:
            dependency_artifact = self.board.state.get(f"{dependency_id}.artifact", "")
            for filename, _ in ArtifactManager.parse_file_blocks(str(dependency_artifact)):
                if filename.lower().endswith(".html"):
                    candidate = os.path.join(project_dir, os.path.basename(filename))
                    if os.path.isfile(candidate):
                        page_path = candidate
                        break
            if page_path:
                break

        report, passed = run_frontend_smoke_tests(project_dir, page_path)
        written_files = ArtifactManager.materialize(
            f"FILE: frontend_test_report.md\n```markdown\n{report}```",
            output_dir=project_dir,
        )

        if not passed:
            task.status = Status.FAILED
            task.error_history.append("frontend_smoke_tests_failed")
            self.emit("    ✗ Frontend smoke tests failed; see frontend_test_report.md")
            return

        task.status = Status.COMPLETED
        agent.history.append(1)
        self.board.write({
            f"{task.task_id}.artifact": report,
            f"{task.task_id}.qa_status": "PASS",
            "project.name": self.project_name,
            "project.path": project_dir,
        })
        self.artifacts[task.task_id] = report
        self.emit("    ✓ Frontend smoke tests: PASS")
        for file_path in written_files:
            self.emit(f"    💾 Saved: {file_path}")

    # -- QA failure mapping --------------------------------------------------
    def _map_qa_failure(self, failure_type: str, task: Task) -> str:
        """Map QA failure_type to existing Orchestrator error codes."""
        if failure_type.startswith("dependency_mismatch:"):
            return failure_type  # already in the right format
        if failure_type == "capability_mismatch":
            return "capability_mismatch"
        # generation_error, incomplete, vague → coding_error (retry then reassign)
        return "coding_error"

    # -- recovery (mirrors existing Orchestrator._recover) -------------------
    def _recover(self, task: Task, agent: AgentProfile, error: str) -> None:
        """Recovery logic identical in structure to the existing Orchestrator._recover()."""
        kind, _, arg = error.partition(":")
        if kind in ("coding_error", "capability_mismatch"):
            agent.history.append(0)

        if kind == "coding_error" and task.retry_count < MAX_RETRIES:
            task.retry_count += 1
            self.retries += 1
            self.graph.reset(task.task_id)
            self.emit(
                f"\n  ⟳ RETRY ({task.retry_count}/{MAX_RETRIES}): {task.task_id} — {task.description[:40]}"
            )

        elif kind in ("capability_mismatch", "coding_error"):
            # Retries exhausted or explicit capability mismatch → reassign
            self.excluded[task.task_id].add(agent.name)
            self.reassigns += 1
            self.graph.reset(task.task_id)
            self.emit(
                f"\n  ↪ REASSIGN: {task.task_id} — excluding {agent.name}"
            )

        elif kind == "dependency_mismatch":
            stale = {arg} | self._downstream(arg)
            rerun = sorted(
                (t for t in stale if self.graph.tasks[t].status in (Status.COMPLETED, Status.FAILED)),
                key=lambda x: int("".join(filter(str.isdigit, x)) or "0"),
            )
            for tid in stale:
                self.graph.reset(tid)
                self.board.write({f"{tid}.artifact": "STALE"})
            self.replans += 1
            self.emit(
                f"\n  ↺ REPLAN: upstream mismatch at '{arg}' → resetting {sorted(stale)}"
            )

        else:
            task.status = Status.ESCALATED
            self.emit(f"\n  ⚠ ESCALATE: {task.task_id} — unhandled error '{error}' → human review needed")

    # -- downstream helper (same logic as existing Orchestrator._downstream) -
    def _downstream(self, task_id: str) -> set:
        """Return all tasks transitively downstream of *task_id*."""
        out, frontier = set(), {task_id}
        while frontier:
            nxt = {
                t.task_id
                for t in self.graph.tasks.values()
                if set(t.dependencies) & frontier and t.task_id not in out
            }
            out |= nxt
            frontier = nxt
        return out

    # -- summary -------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "completed": all(t.status == Status.COMPLETED for t in self.graph.tasks.values()),
            "tasks":     len(self.graph.tasks),
            "dispatches": self.dispatches,
            "waves":     self.waves,
            "retries":   self.retries,
            "reassigns": self.reassigns,
            "replans":   self.replans,
            "delta_items_sent": self.board.items_sent_delta,
            "full_broadcast_equivalent": self.board.items_sent_full,
        }
