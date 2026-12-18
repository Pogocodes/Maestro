"""Adapter: converts Planner JSON output into the existing TaskGraph / Task objects.

This is the critical bridge between the LLM planning layer and the existing
orchestration core. We do NOT create a second DAG implementation — we feed
the Planner's output directly into the existing Task and TaskGraph classes.

The existing TaskGraph.validate() is called after conversion to ensure:
  - No unknown dependency references
  - No cycles (Kahn's algorithm)
"""
from __future__ import annotations

from maestro_core import Task, TaskGraph


def planner_output_to_taskgraph(plan: dict) -> TaskGraph:
    """Convert Planner JSON output to the existing TaskGraph.

    Args:
        plan: Validated dict from PlannerAgent.plan(), containing:
              project, summary, tasks (list of task dicts).

    Returns:
        A fully constructed and validated TaskGraph.

    Raises:
        ValueError: If the resulting graph has missing deps or cycles.
                    These are caught by the existing TaskGraph.validate().
    """
    graph = TaskGraph()

    for task_data in plan["tasks"]:
        task = Task(
            task_id=task_data["id"],
            description=task_data["description"],
            required_capabilities=task_data["required_capabilities"],
            dependencies=task_data.get("dependencies", []),
        )
        graph.add(task)

    # Delegate all validation to the EXISTING implementation:
    # - unknown dependency check
    # - Kahn's cycle detection
    graph.validate()

    return graph


def render_task_tree(graph: TaskGraph) -> str:
    """Render the TaskGraph as a simple text tree showing levels and dependencies."""
    lines = []
    levels = graph.levels()

    lines.append("Task Dependency Graph:")
    lines.append("")

    for i, level in enumerate(levels):
        prefix = f"  L{i} (parallel): " if len(level) > 1 else f"  L{i}: "
        lines.append(prefix + ", ".join(level))

        # Show what each task at this level depends on
        for tid in level:
            task = graph.tasks[tid]
            if task.dependencies:
                lines.append(f"       {tid} ← depends on: {', '.join(task.dependencies)}")

    lines.append("")
    lines.append("Parallel-ready groups:")
    for i, level in enumerate(levels):
        if len(level) > 1:
            lines.append(f"  Level {i}: {', '.join(level)} (can run in parallel)")

    return "\n".join(lines)
