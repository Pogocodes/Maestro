"""Planner Agent — decomposes a natural-language requirement into a structured task list.

The Planner asks Qwen3:8b to dynamically decompose the requirement.
The task list is NOT hard-coded; it emerges from the LLM's analysis.

Output schema (JSON):
{
  "project": "<short project name>",
  "summary": "<one-paragraph description>",
  "tasks": [
    {
      "id": "T1",
      "description": "<what this task produces>",
      "required_capabilities": ["<cap1>", "<cap2>"],
      "dependencies": [],
      "complexity": "low|medium|high",
      "priority": 1
    },
    ...
  ]
}

Each task must have: id, description, required_capabilities, dependencies.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from agents.base_agent import AgentConfig, BaseAgent

if TYPE_CHECKING:
    from llm.ollama_client import OllamaClient


# ---------------------------------------------------------------------------
# Planner system prompt
# ---------------------------------------------------------------------------
PLANNER_SYSTEM = """You are the Planner Agent in the Maestro multi-agent orchestration framework.
Your objective: Analyze a software engineering requirement and decompose it into concrete, executable tasks.

Rules:
1. Produce ONLY valid JSON — no markdown, no prose, no explanation outside the JSON.
2. Each task must have: id (T1, T2, ...), description, required_capabilities (list of strings), dependencies (list of task ids).
3. dependencies must only reference task ids that appear EARLIER in the list.
4. required_capabilities should be exact matches from this list ONLY: analysis, planning, requirements, decomposition, architecture_planning, documentation, market_analysis, business_model, financials, operations, strategy, business_planning, frontend, frontend_design, html, css, javascript, backend, python_backend, api_design, database, implementation, coding, integration, testing, validation, quality_assurance, frontend_testing, backend_testing, consistency, code_review.
5. Tasks must form a valid DAG (no circular dependencies).
6. For simple website requests, generate simple HTML, CSS, JavaScript static websites. Target approx: T1 Requirements, T2 UI Design, T3 Frontend, T4 Testing, T5 Documentation.
7. For document/business plan requests, decompose into specific sections to avoid huge LLM generations. Target approx: T1 Market Analysis, T2 Business Model, T3 Financials, T4 Operations, T5 Strategy, T6 Final Documentation/Synthesis.
8. Keep individual outputs concise enough for a single task.
9. The first task should always be requirements/analysis with no dependencies.

Output format — respond with ONLY this JSON structure:
{
  "project": "<short_project_name_without_spaces>",
  "summary": "<one paragraph>",
  "tasks": [
    {
      "id": "T1",
      "description": "<what this task produces>",
      "required_capabilities": ["<cap>"],
      "dependencies": [],
      "complexity": "low|medium|high",
      "priority": 1
    }
  ]
}"""


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------
class PlannerAgent(BaseAgent):
    """LLM-powered planner that dynamically decomposes requirements into tasks."""

    def __init__(self, llm: "OllamaClient") -> None:
        config = AgentConfig(
            name="PlannerAgent",
            role="Requirements Analyst & Task Decomposer",
            objective="Decompose software engineering requirements into a dependency-aware task DAG",
            capabilities=[
                "analysis", "planning", "requirements", "decomposition",
                "architecture_planning", "documentation", "market_analysis",
                "business_model", "financials", "operations", "strategy",
                "business_planning",
            ],
            constraints=[
                "Output must be valid JSON only",
                "Dependencies must reference existing task IDs",
                "No circular dependencies",
                "For websites, target ~5 tasks (Requirements, UI, Frontend, Test, Docs)",
                "For long documents (like business plans), break into separate section tasks",
            ],
            output_schema=PLANNER_SYSTEM,
        )
        super().__init__(config, llm)

    def plan(self, requirement: str, repair_attempts: int = 3) -> dict:
        """Decompose *requirement* into a structured task plan.

        Returns a validated dict with keys: project, summary, tasks.
        Raises ValueError if a valid plan cannot be obtained after *repair_attempts*.
        """
        user_prompt = (
            f"Software Engineering Requirement:\n\n{requirement}\n\n"
            "Decompose this into tasks. Respond with ONLY the JSON structure specified."
        )
        data = self.llm.chat_json(
            PLANNER_SYSTEM,
            user_prompt,
            temperature=0.3,
            repair_attempts=repair_attempts,
        )
        return _validate_plan(data)


# ---------------------------------------------------------------------------
# Plan validation
# ---------------------------------------------------------------------------
def _validate_plan(data: dict) -> dict:
    """Validate planner output structure. Raises ValueError on structural problems."""
    if not isinstance(data, dict):
        raise ValueError(f"Plan must be a JSON object, got {type(data).__name__}")
    for key in ("project", "summary", "tasks"):
        if key not in data:
            raise ValueError(f"Plan missing required key: '{key}'")
    if not isinstance(data["tasks"], list) or len(data["tasks"]) == 0:
        raise ValueError("Plan must contain at least one task")

    seen_ids: set[str] = set()
    for i, task in enumerate(data["tasks"]):
        # Required fields
        for field in ("id", "description", "required_capabilities", "dependencies"):
            if field not in task:
                raise ValueError(f"Task[{i}] missing field '{field}'")

        tid = task["id"]
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"Task[{i}] has invalid id: {tid!r}")

        if not isinstance(task["required_capabilities"], list):
            raise ValueError(f"Task {tid}: required_capabilities must be a list")
        if not isinstance(task["dependencies"], list):
            raise ValueError(f"Task {tid}: dependencies must be a list")

        # Dependencies must reference previously declared tasks
        for dep in task["dependencies"]:
            if dep not in seen_ids:
                raise ValueError(
                    f"Task {tid} depends on '{dep}' which has not been declared yet. "
                    "Dependencies must reference earlier tasks."
                )
        seen_ids.add(tid)

    return data
