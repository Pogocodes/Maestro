import unittest
from maestro_core import (Task, TaskGraph, Status, AgentProfile, Blackboard, Orchestrator,
                          score, rank_agents, build_demo_graph, build_demo_profiles, DEMO_FAULTS)


class TestTaskGraph(unittest.TestCase):
    def test_cycle_is_rejected(self):
        g = TaskGraph()
        g.add(Task("A", "a", ["x"], ["B"])); g.add(Task("B", "b", ["x"], ["A"]))
        with self.assertRaises(ValueError):
            g.validate()

    def test_missing_dependency_is_rejected(self):
        g = TaskGraph(); g.add(Task("A", "a", ["x"], ["Z"]))
        with self.assertRaises(ValueError):
            g.validate()

    def test_levels_group_independent_tasks(self):
        self.assertEqual(build_demo_graph().levels()[1], ["T2", "T3", "T4", "T5"])


class TestCapabilityMatching(unittest.TestCase):
    def setUp(self):
        self.profiles = build_demo_profiles()
        self.task = Task("X", "sql review", ["database"])

    def test_specialist_is_selected(self):
        best = rank_agents(self.profiles, self.task)[0][1]
        self.assertEqual(best.name, "db_agent")

    def test_failed_history_lowers_score(self):
        p = AgentProfile("p", {"database": .9}); before = score(p, self.task)[0]
        p.history.extend([0, 0, 0]); self.assertLess(score(p, self.task)[0], before)

    def test_excluded_agent_is_skipped(self):
        best = rank_agents(self.profiles, self.task, exclude={"db_agent"})[0][1]
        self.assertNotEqual(best.name, "db_agent")


class TestBlackboard(unittest.TestCase):
    def test_delta_contains_only_new_items(self):
        b = Blackboard(); b.write({"a": 1}); v = b.version; b.write({"b": 2})
        self.assertEqual(b.delta_since(v), {"b": 2})

    def test_gap_zero_when_synced_and_positive_when_stale(self):
        b = Blackboard(); b.write({"a": 1, "b": 2})
        self.assertEqual(b.gap({"a": 1, "b": 2}), 0.0)
        self.assertGreater(b.gap({"a": 1}), 0.0)


class TestRecovery(unittest.TestCase):
    def run_demo(self, faults):
        o = Orchestrator(build_demo_graph(), build_demo_profiles(), faults, verbose=False)
        return o, o.run()

    def test_fault_free_run_completes(self):
        o, ok = self.run_demo({}); self.assertTrue(ok); self.assertEqual(o.dispatches, 11)

    def test_all_three_recovery_paths_complete_the_run(self):
        o, ok = self.run_demo(DEMO_FAULTS)
        self.assertTrue(ok)
        self.assertEqual((o.retries, o.reassigns, o.replans), (1, 1, 1))

    def test_reassignment_avoids_failed_agent(self):
        o, _ = self.run_demo({"T7": ["capability_mismatch"]})
        self.assertNotEqual(o.graph.tasks["T7"].assigned_agent, "ui_agent")

    def test_unknown_error_escalates(self):
        o, ok = self.run_demo({"T2": ["unknown_failure"]})
        self.assertFalse(ok); self.assertEqual(o.graph.tasks["T2"].status, Status.ESCALATED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
