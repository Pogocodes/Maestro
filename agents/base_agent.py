"""Base agent abstraction for Maestro.

An "agent" in Maestro is NOT a separate downloaded model.
It is a runtime configuration of the shared Qwen3:8b model:
different system prompt, objective, constraints, and output schema —
but the same underlying LLM.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.ollama_client import OllamaClient


# ---------------------------------------------------------------------------
# AgentConfig — runtime identity of an agent instance
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    """Runtime configuration that defines an agent's identity and behaviour.

    All agents share the same Qwen3:8b model; they differ only in these fields.
    """
    name:         str
    role:         str
    objective:    str
    capabilities: list[str]
    model:        str        = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL", "qwen3:8b"))
    constraints:  list[str]  = field(default_factory=list)
    output_schema: str       = ""

    def system_prompt(self, include_schema: bool = True) -> str:
        """Build a coherent system prompt from this config."""
        parts = [
            f"You are {self.name}, a {self.role} agent in the Maestro multi-agent orchestration framework.",
            f"Your objective: {self.objective}",
        ]
        if self.capabilities:
            parts.append(f"Your core capabilities: {', '.join(self.capabilities)}.")
        if self.constraints:
            parts.append("Constraints:")
            for c in self.constraints:
                parts.append(f"  - {c}")
        if self.output_schema and include_schema:
            parts.append(f"\nOutput format:\n{self.output_schema}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Universal rules for artifact generation
# ---------------------------------------------------------------------------
ARTIFACT_GENERATION_RULES = """
Rules for generating artifacts:
1. Produce REAL, COMPLETE content — never truncate mid-sentence or mid-code-block.
2. ALWAYS finish your response — if you are running out of space, summarize the remaining parts briefly rather than cutting off.
3. Keep your artifact concise but comprehensive. For long documents, focus on the specific section assigned to you.
4. ONLY generate full source code if explicitly requested.
5. For ALL generated files (code, markdown, text), you MUST use exactly this format:
FILE: filename.ext
```language
content
```
For example, for a document artifact like a market analysis:
FILE: market_analysis.md
```markdown
# Market Analysis
...
```
6. The artifact should be immediately useful to a software engineer or product manager.
7. Be specific to the project context and assigned task.
"""


# ---------------------------------------------------------------------------
# BaseAgent — thin wrapper that injects AgentConfig into LLM calls
# ---------------------------------------------------------------------------
class BaseAgent:
    """Base class for all Maestro agents.

    Subclasses override ``run()`` to implement their specific logic.
    """

    def __init__(self, config: AgentConfig, llm: "OllamaClient") -> None:
        self.config = config
        self.llm    = llm

    def execute(
        self,
        project_name:     str,
        requirement:      str,
        task_id:          str,
        task_description: str,
        capabilities:     list[str],
        blackboard_delta: dict,
        dependencies_done: list[str],
        validation_criteria: str = "",
    ) -> str:
        """Execute a development task and return the generated artifact."""
        
        context_parts = [
            f"PROJECT: {project_name}",
            f"ORIGINAL REQUIREMENT:\n{requirement}",
            f"YOUR ASSIGNED TASK ({task_id}): {task_description}",
            f"REQUIRED CAPABILITIES: {', '.join(capabilities)}",
        ]

        if dependencies_done:
            context_parts.append(f"COMPLETED UPSTREAM TASKS: {', '.join(dependencies_done)}")

        if blackboard_delta:
            context_parts.append("RELEVANT ARTIFACTS FROM UPSTREAM TASKS:")
            for key, value in blackboard_delta.items():
                if ".artifact" in key or ".result" in key:
                    artifact_text = str(value)
                    if len(artifact_text) > 1500:
                        artifact_text = artifact_text[:1500] + "\n... [truncated for context]"
                    context_parts.append(f"\n--- {key} ---\n{artifact_text}")

        if validation_criteria:
            context_parts.append(f"VALIDATION CRITERIA: {validation_criteria}")

        user_prompt = "\n\n".join(context_parts) + (
            "\n\nGenerate the engineering artifact for your assigned task. "
            "Be detailed, specific, and immediately useful."
        )
        
        # When executing, do not append JSON output schemas from plan/validate logic
        sys_prompt = self.config.system_prompt(include_schema=False) + ARTIFACT_GENERATION_RULES
        return self.llm.chat(sys_prompt, user_prompt, temperature=0.4)

    def run(self, task_input: str) -> str:
        """Execute the agent's primary task.  Subclasses should override this."""
        return self.llm.chat(self.config.system_prompt(), task_input)

    def run_json(self, task_input: str, repair_attempts: int = 3) -> dict:
        """Execute and expect a JSON response."""
        return self.llm.chat_json(
            self.config.system_prompt(),
            task_input,
            repair_attempts=repair_attempts,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.config.name!r}, role={self.config.role!r})"
