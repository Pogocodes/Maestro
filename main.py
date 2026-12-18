"""Maestro CLI — Dynamic Self-Organizing Multi-Agent Intelligence Framework.

Run:
    python main.py

The demonstration uses Ollama + Qwen3:8b locally. No cloud APIs.

Architecture:
  Natural language requirement
    → PlannerAgent (Qwen3:8b)         [dynamic task decomposition]
    → existing TaskGraph              [DAG validation, Kahn's cycle check]
    → existing rank_agents()          [capability matching]
    → LLMOrchestrator                 [dispatch loop]
    → DeveloperAgent (Qwen3:8b)       [artifact generation]
    → QAAgent (Qwen3:8b)              [structured PASS/FAIL validation]
    → existing _recover()             [retry / reassign / replan]
    → existing Blackboard             [delta synchronisation]
    → Final validated artifacts
"""
from __future__ import annotations

import os
import sys
import argparse
import textwrap
import time

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError with box-drawing chars)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Ensure imports resolve from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm.ollama_client import OllamaClient, OllamaConnectionError, OllamaModelError
from agents.planner_agent import PlannerAgent
from orchestration.adapter import planner_output_to_taskgraph, render_task_tree
from orchestration.registry import build_llm_profiles
from orchestration.llm_orchestrator import LLMOrchestrator
from maestro_core import rank_agents, score


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
BANNER = r"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║          M A E S T R O                                           ║
║          Dynamic Self-Organizing Multi-Agent Intelligence        ║
║          Framework                                               ║
║                                                                  ║
║          Orchestration Core  +  Ollama / Qwen3:8b                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""

SECTION_WIDTH = 66


def section(title: str) -> None:
    print()
    print("─" * SECTION_WIDTH)
    print(f"  {title}")
    print("─" * SECTION_WIDTH)


def subsection(title: str) -> None:
    print(f"\n  ┌── {title}")


def tick(msg: str) -> None:
    print(f"  ✓  {msg}")


def info(msg: str) -> None:
    print(f"  ℹ  {msg}")


def warn(msg: str) -> None:
    print(f"  ⚠  {msg}")


def wrap(text: str, width: int = 60, indent: str = "     ") -> str:
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def display_artifact(task_id: str, artifact: str, max_lines: int = 30) -> None:
    lines = artifact.strip().split("\n")
    preview = lines[:max_lines]
    print()
    print(f"  ┌── Artifact: {task_id}")
    for line in preview:
        print(f"  │  {line}")
    if len(lines) > max_lines:
        print(f"  │  ... [{len(lines) - max_lines} more lines]")
    print(f"  └──")


# ---------------------------------------------------------------------------
# Capability matching display
# ---------------------------------------------------------------------------
def show_capability_matching(graph, profiles) -> None:
    section("4. CAPABILITY MATCHING")
    print()
    for task in graph.tasks.values():
        print(f"  Task {task.task_id}: {task.description}")
        print(f"  Required capabilities: {', '.join(task.required_capabilities)}")
        ranked = rank_agents(profiles, task)
        for (total, (c, r, conf)), agent in ranked:
            marker = "→ SELECTED" if agent == ranked[0][1] else "  "
            print(f"    {marker} {agent.name:<12}  "
                  f"Score={total:.3f}  C={c:.2f}  R={r:.2f}  Conf={conf:.2f}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
DEMO_REQUIREMENT = (
    "Design a simple resort website for Lake Gardenia with a homepage, room listing, "
    "booking form, contact section, database design, and testing. "
    "Keep the plan to approximately 5-6 meaningful tasks."
)


def classify_artifact_type(requirement: str) -> str:
    req = requirement.lower()
    if "website" in req or "landing page" in req or "html" in req:
        return "WEBSITE"
    if "business plan" in req or "document" in req or "documentation" in req:
        return "DOCUMENT"
    if "report" in req:
        return "REPORT"
    if "python" in req or "app" in req or "code" in req or "software" in req:
        return "CODE"
    return "UNKNOWN"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Maestro: Dynamic Self-Organizing Multi-Agent Intelligence Framework"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run the built-in expense management demo without prompting"
    )
    parser.add_argument(
        "--requirement", type=str, default="",
        help="Provide a requirement directly (skips interactive prompt)"
    )
    args = parser.parse_args()

    print(BANNER)

    # ── 0. Get requirement ──────────────────────────────────────────────────
    section("0. SOFTWARE REQUIREMENT")
    print()
    print("  Default demo requirement:")
    print(wrap(DEMO_REQUIREMENT))
    print()

    if args.requirement:
        requirement = args.requirement.strip()
        print(f"  Using provided requirement.")
    elif args.demo or not sys.stdin.isatty():
        # Non-interactive: use demo requirement
        requirement = DEMO_REQUIREMENT
        print(f"  Using demo requirement.")
    else:
        try:
            user_input = input("  Press Enter to use demo, or type your own requirement:\n  > ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = ""
        requirement = user_input if user_input else DEMO_REQUIREMENT

    print()
    print(wrap(requirement))
    
    artifact_type = classify_artifact_type(requirement)

    # ── 1. Verify Ollama ────────────────────────────────────────────────────
    section("1. OLLAMA / LLM VERIFICATION")
    print()
    llm = OllamaClient()
    print(f"  Base URL : {llm.base_url}")
    print(f"  Model    : {llm.model}")
    print()

    print("  Checking Ollama connection...", end=" ", flush=True)
    if not llm.ping():
        print("FAIL", flush=True)
        print()
        print("  ERROR: Cannot reach Ollama.")
        print("    Run: ollama serve")
        sys.exit(1)
    print("OK", flush=True)

    print(f"  Checking model ({llm.model})...", end=" ", flush=True)
    if not llm.check_model():
        print("FAIL", flush=True)
        print()
        print(f"  ERROR: Model '{llm.model}' not found.")
        print(f"    Run: ollama pull {llm.model}")
        sys.exit(1)
    print("OK", flush=True)

    # ── 2. Planner ──────────────────────────────────────────────────────────
    section("2. DYNAMIC TASK DECOMPOSITION")
    print()
    print("  PlannerAgent -> Qwen3:8b", flush=True)
    print("  [i] Asking Qwen3:8b to decompose the requirement into tasks...", flush=True)
    print("  [i] (This may take 30-90 seconds — Qwen3:8b is thinking)", flush=True)
    print()

    planner = PlannerAgent(llm)
    t0 = time.time()
    try:
        plan = planner.plan(requirement)
    except ValueError as exc:
        print(f"  ✗ Planner failed: {exc}")
        sys.exit(1)
    elapsed = time.time() - t0

    tick(f"Decomposition complete ({elapsed:.1f}s)")
    print()
    print(f"  Project : {plan['project']}")
    print()
    print("  Summary :")
    print(wrap(plan['summary'], width=62))
    print()
    print(f"  Tasks generated: {len(plan['tasks'])}")
    print()

    for task in plan["tasks"]:
        deps_str = f"  ← {', '.join(task['dependencies'])}" if task["dependencies"] else ""
        print(f"    {task['id']:<4} {task['description']:<45} {deps_str}")

    # ── 3. Task Graph ───────────────────────────────────────────────────────
    section("3. TASK GRAPH (Existing TaskGraph + Kahn's Validation)")
    print()
    try:
        graph = planner_output_to_taskgraph(plan)
    except ValueError as exc:
        print(f"  ✗ TaskGraph validation failed: {exc}")
        sys.exit(1)

    tick("DAG validated — no cycles, no missing dependencies")
    print()
    print(render_task_tree(graph))

    # ── 4. Capability matching ──────────────────────────────────────────────
    profiles = build_llm_profiles()
    show_capability_matching(graph, profiles)

    # ── 5–11. LLM Orchestration ─────────────────────────────────────────────
    section("5. ORCHESTRATION  (Waves → Agent Execution → QA → Recovery)")
    print()
    print("  Each task: DeveloperAgent → Qwen3:8b → artifact")
    print("             QAAgent → Qwen3:8b → PASS/FAIL")
    print("             On FAIL: existing retry/reassign/replan logic")
    print()

    messages: list[str] = []

    def progress(msg: str) -> None:
        print(msg)
        messages.append(msg)

    orch = LLMOrchestrator(
        graph=graph,
        profiles=profiles,
        llm=llm,
        project_name=plan["project"],
        requirement=requirement,
        progress_cb=progress,
    )

    t0 = time.time()
    try:
        completed = orch.run()
    except KeyboardInterrupt:
        print("\n\n  Interrupted by user.")
        completed = False
    elapsed = time.time() - t0

    # ── 12. Blackboard state ────────────────────────────────────────────────
    section("12. BLACKBOARD STATE  (Delta-Synchronised)")
    print()
    print(f"  Final version      : {orch.board.version}")
    print(f"  Total state keys   : {len(orch.board.state)}")
    print(f"  Items via delta    : {orch.board.items_sent_delta}")
    print(f"  Full-broadcast eq. : {orch.board.items_sent_full}")
    if orch.board.items_sent_full > 0:
        savings = 1.0 - orch.board.items_sent_delta / orch.board.items_sent_full
        print(f"  Delta savings      : {savings:.0%}")

    # ── 13. Final result ────────────────────────────────────────────────────
    print()
    print("═════════════════════════════════════════════════════")
    print("                 MAESTRO RESULT")
    print("═════════════════════════════════════════════════════")
    print()
    print("Requirement:")
    print(wrap(requirement))
    print()
    print("✓ Requirement analyzed")
    print("✓ Tasks dynamically generated")
    print("✓ DAG validated")
    print("✓ Agents selected")
    print("✓ Tasks executed")
    
    project_dir = orch.board.state.get("project.path")
    
    # Verify artifacts physically exist and are not empty
    materialized = False
    valid_files = []
    if project_dir and os.path.exists(project_dir):
        from pathlib import Path
        p = Path(project_dir)
        for f in p.iterdir():
            if f.is_file() and f.stat().st_size > 0:
                valid_files.append(f.name)
        if valid_files:
            materialized = True

    if completed and materialized:
        print("✓ Artifacts materialized")
        print()
        print("Artifact Type:")
        print(f"  {artifact_type}")
        print()
        print("Project:")
        print(f"  {project_dir}")
        print()
        print("Files:")
        for f in valid_files:
            print(f"  ✓ {f}")
        print()
        
        server_process = None
        if artifact_type == "WEBSITE":
            print("Local URL:")
            print("  http://localhost:8000")
            print()
            import subprocess
            server_process = subprocess.Popen(
                [sys.executable, "-m", "http.server", "8000"],
                cwd=project_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
    else:
        print("✗ Artifact materialization failed or incomplete")
        print("✗ Some tasks remain incomplete or no files generated.")
        
    status_str = "✓ ALL TASKS COMPLETED" if completed else "✗ SOME TASKS INCOMPLETE"
    
    s = orch.summary()
    print()
    print("Status:")
    print(f"  {status_str}")
    print()
    print("Orchestration:")
    print(f"  Tasks: {s['tasks']}")
    print(f"  Dispatches: {s['dispatches']}")
    print(f"  Retries: {s['retries']}")
    print(f"  Reassignments: {s['reassigns']}")
    print(f"  Replans: {s['replans']}")
    print()
    print("═════════════════════════════════════════════════════")
    
    if completed and materialized and artifact_type == "WEBSITE" and server_process:
        print("\nPress Ctrl+C to stop the server and exit.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            server_process.terminate()

if __name__ == "__main__":
    main()
