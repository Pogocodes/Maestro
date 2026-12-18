"""Tests for PlannerAgent and the planner → TaskGraph adapter.

All tests are deterministic (no live LLM calls) — they use known-good
and known-bad plan structures to verify parsing, validation, and conversion.
"""
import unittest
from unittest.mock import MagicMock, patch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.planner_agent import PlannerAgent, _validate_plan
from orchestration.adapter import planner_output_to_taskgraph
from maestro_core import Task, TaskGraph, Status


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
GOOD_PLAN = {
    "project": "Expense Manager",
    "summary": "A system for students to track expenses.",
    "tasks": [
        {
            "id": "T1",
            "description": "Requirements Analysis",
            "required_capabilities": ["analysis", "planning"],
            "dependencies": [],
            "complexity": "low",
            "priority": 1,
        },
        {
            "id": "T2",
            "description": "Database Schema Design",
            "required_capabilities": ["database", "sql"],
            "dependencies": ["T1"],
            "complexity": "medium",
            "priority": 2,
        },
        {
            "id": "T3",
            "description": "Backend API",
            "required_capabilities": ["api", "backend"],
            "dependencies": ["T1"],
            "complexity": "high",
            "priority": 2,
        },
        {
            "id": "T4",
            "description": "QA and Validation",
            "required_capabilities": ["testing", "validation"],
            "dependencies": ["T2", "T3"],
            "complexity": "medium",
            "priority": 3,
        },
    ],
}


# ---------------------------------------------------------------------------
# Plan validation tests
# ---------------------------------------------------------------------------
class TestValidatePlan(unittest.TestCase):

    def test_good_plan_passes(self):
        result = _validate_plan(GOOD_PLAN)
        self.assertEqual(result["project"], "Expense Manager")
        self.assertEqual(len(result["tasks"]), 4)

    def test_missing_project_raises(self):
        bad = {k: v for k, v in GOOD_PLAN.items() if k != "project"}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_missing_summary_raises(self):
        bad = {k: v for k, v in GOOD_PLAN.items() if k != "summary"}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_missing_tasks_raises(self):
        bad = {k: v for k, v in GOOD_PLAN.items() if k != "tasks"}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_empty_tasks_list_raises(self):
        bad = {**GOOD_PLAN, "tasks": []}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_task_missing_id_raises(self):
        task = {"description": "x", "required_capabilities": [], "dependencies": []}
        bad = {**GOOD_PLAN, "tasks": [task]}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_task_forward_dependency_raises(self):
        """A task that depends on a task declared AFTER it should be rejected."""
        bad_tasks = [
            {"id": "T1", "description": "A", "required_capabilities": ["x"], "dependencies": ["T2"]},
            {"id": "T2", "description": "B", "required_capabilities": ["x"], "dependencies": []},
        ]
        bad = {**GOOD_PLAN, "tasks": bad_tasks}
        with self.assertRaises(ValueError):
            _validate_plan(bad)

    def test_non_list_capabilities_raises(self):
        bad_task = {
            "id": "T1", "description": "x",
            "required_capabilities": "not_a_list",  # should be a list
            "dependencies": [],
        }
        bad = {**GOOD_PLAN, "tasks": [bad_task]}
        with self.assertRaises(ValueError):
            _validate_plan(bad)


# ---------------------------------------------------------------------------
# Adapter tests (planner_output_to_taskgraph)
# ---------------------------------------------------------------------------
class TestPlannerAdapter(unittest.TestCase):

    def test_good_plan_produces_valid_taskgraph(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        self.assertIsInstance(graph, TaskGraph)
        self.assertEqual(len(graph.tasks), 4)

    def test_task_ids_match(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        self.assertIn("T1", graph.tasks)
        self.assertIn("T4", graph.tasks)

    def test_dependencies_are_preserved(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        self.assertEqual(graph.tasks["T4"].dependencies, ["T2", "T3"])

    def test_capabilities_are_preserved(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        self.assertIn("database", graph.tasks["T2"].required_capabilities)

    def test_initial_task_statuses_are_created(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        for task in graph.tasks.values():
            self.assertEqual(task.status, Status.CREATED)

    def test_levels_work_on_converted_graph(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        levels = graph.levels()
        # T1 is level 0 (no deps)
        self.assertIn("T1", levels[0])
        # T2 and T3 are level 1 (depend only on T1)
        self.assertIn("T2", levels[1])
        self.assertIn("T3", levels[1])
        # T4 is level 2 (depends on T2 and T3)
        self.assertIn("T4", levels[2])

    def test_ready_tasks_initially_only_root(self):
        graph = planner_output_to_taskgraph(GOOD_PLAN)
        ready = graph.ready()
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0].task_id, "T1")

    def test_cyclic_plan_raises_on_conversion(self):
        """The existing TaskGraph.validate() should catch a cycle."""
        cyclic_plan = {
            **GOOD_PLAN,
            "tasks": [
                {"id": "T1", "description": "A", "required_capabilities": ["x"], "dependencies": ["T2"]},
                {"id": "T2", "description": "B", "required_capabilities": ["x"], "dependencies": ["T1"]},
            ],
        }
        with self.assertRaises(ValueError):
            planner_output_to_taskgraph(cyclic_plan)

    def test_missing_dependency_raises_on_conversion(self):
        """The existing TaskGraph.validate() should catch unknown deps."""
        bad_plan = {
            **GOOD_PLAN,
            "tasks": [
                {"id": "T1", "description": "A", "required_capabilities": ["x"], "dependencies": ["T99"]},
            ],
        }
        # Note: T1 references T99 which doesn't exist
        # The adapter adds T1 first, then validate() catches the missing dep
        with self.assertRaises(ValueError):
            planner_output_to_taskgraph(bad_plan)


# ---------------------------------------------------------------------------
# PlannerAgent mock tests (no live LLM)
# ---------------------------------------------------------------------------
class TestPlannerAgentMocked(unittest.TestCase):

    def _make_planner(self, return_value):
        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = return_value
        return PlannerAgent(llm=mock_llm)

    def test_plan_returns_validated_dict(self):
        planner = self._make_planner(GOOD_PLAN)
        result = planner.plan("Build an expense manager")
        self.assertEqual(result["project"], "Expense Manager")
        self.assertEqual(len(result["tasks"]), 4)

    def test_plan_propagates_validation_error(self):
        bad_plan = {"project": "X", "summary": "Y", "tasks": []}
        planner = self._make_planner(bad_plan)
        with self.assertRaises(ValueError):
            planner.plan("Build something")

    def test_planner_calls_llm_with_requirement(self):
        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = GOOD_PLAN
        planner = PlannerAgent(llm=mock_llm)
        planner.plan("My specific requirement")
        call_args = mock_llm.chat_json.call_args
        # user_prompt should contain the requirement
        self.assertIn("My specific requirement", call_args[0][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
