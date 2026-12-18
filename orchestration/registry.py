"""Agent profile registry for the LLM-backed Maestro system.

These AgentProfile objects use the EXISTING maestro_core.AgentProfile class.
They represent the three logical runtime configurations of Qwen3:8b:
  - planner    → analysis, planning, decomposition
  - developer  → architecture, backend, frontend, database, api, etc.
  - qa         → testing, validation, review

The skills dict maps capability name → proficiency score in [0, 1].
These scores are fed into the EXISTING score() / rank_agents() functions.

IMPORTANT: All three profiles use the same qwen3:8b model.
           They differ only in system prompts and context.
"""
from __future__ import annotations

from maestro_core import AgentProfile


def build_llm_profiles() -> list[AgentProfile]:
    """Return the three base AgentProfiles for the LLM-backed orchestration.

    Skills are defined broadly so the existing capability-matching heuristic
    can make meaningful distinctions between planner / developer / qa.
    """
    return [
        AgentProfile(
            name="planner",
            skills={
                "analysis": 0.95,
                "planning": 0.95,
                "requirements": 0.95,
                "decomposition": 0.95,
                "architecture_planning": 0.90,
                "documentation": 0.85,
                "market_analysis": 0.90,
                "business_model": 0.90,
                "financials": 0.90,
                "operations": 0.90,
                "strategy": 0.90,
                "business_planning": 0.90,
            },
        ),
        AgentProfile(
            name="developer",
            skills={
                "frontend": 0.95,
                "frontend_design": 0.90,
                "html": 0.95,
                "css": 0.95,
                "javascript": 0.95,
                "backend": 0.95,
                "python_backend": 0.95,
                "api_design": 0.90,
                "database": 0.90,
                "implementation": 0.95,
                "coding": 0.95,
                "integration": 0.90,
            },
        ),
        AgentProfile(
            name="qa",
            skills={
                "testing": 0.95,
                "validation": 0.95,
                "quality_assurance": 0.95,
                "frontend_testing": 0.90,
                "backend_testing": 0.90,
                "consistency": 0.90,
                "code_review": 0.90,
            },
        ),
    ]
