"""Member 6: Simple tests for logger, CLI, ML tool, and the 6 scenario logs."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent.logger import create_log_entry, save_run_log
import app
from tests.run_scenarios import run_harness
from tools.ml_tool import predict_credit_risk


def _load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Member6Tests(unittest.TestCase):
    def test_log_entry_rules(self) -> None:
        tool_entry = create_log_entry(
            1,
            "predict_credit_risk",
            "Check risk",
            {"loan_amount": 20000},
            '{"status": "ok", "risk_category": "Low"}',
        )
        self.assertEqual(tool_entry["tool_output"]["risk_category"], "Low")

        for action in ("ask_user", "final_answer"):
            entry = create_log_entry(2, action, "Done", {"x": 1}, {"y": 2})
            self.assertIsNone(entry["tool_input"])
            self.assertIsNone(entry["tool_output"])

        with self.assertRaises(ValueError):
            create_log_entry(1, "bad_action")

    def test_save_run_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = [create_log_entry(1, "ask_user", "Need income")]
            path = save_run_log(logs, "Assess me", "Please share income.", scenario="demo", log_dir=tmp)
            self.assertTrue(os.path.exists(path))
            data = _load_json(path)
            self.assertEqual(data["iterations_used"], 1)
            self.assertEqual(len(data["logs"]), 1)

    def test_app_with_mock_graph(self) -> None:
        class FakeGraph:
            def invoke(self, state):
                return {
                    "messages": state["messages"] + [("assistant", "Advisory result.")],
                    "iteration": 1,
                    "tool_logs": [create_log_entry(1, "final_answer", "Answered")],
                }

        with patch.dict(sys.modules, {"agent.graph": SimpleNamespace(graph=FakeGraph())}):
            answer, logs, _ = app.run_turn("Check loan")
            self.assertEqual(answer, "Advisory result.")
            self.assertEqual(logs[0]["action"], "final_answer")

    def test_real_ml_tool(self) -> None:
        ok = predict_credit_risk(35, 250000, 8, 20000, "EDUCATION", False)
        self.assertEqual(ok["status"], "ok")
        err = predict_credit_risk(30, 0, 3, 50000, "CAR", False)
        self.assertEqual(err["status"], "error")

    def test_six_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = run_harness(log_dir=tmp)
            self.assertEqual(len(paths), 6)
            by_name = {os.path.basename(p): _load_json(p) for p in paths}
            self.assertEqual(by_name["scenario_1_complete_data.json"]["logs"][0]["tool_output"]["status"], "ok")
            self.assertEqual(by_name["scenario_2_missing_data.json"]["logs"][0]["action"], "ask_user")
            self.assertEqual(by_name["scenario_3_theoretical_question.json"]["logs"][0]["action"], "search_lending_policies")
            self.assertEqual(by_name["scenario_4_invalid_inputs.json"]["logs"][0]["tool_output"]["status"], "error")
            self.assertEqual(by_name["scenario_5_max_iterations.json"]["iterations_used"], 5)
            self.assertIn("available_loan_products", by_name["scenario_6_unknown_loan_product.json"]["logs"][0]["tool_output"])


if __name__ == "__main__":
    unittest.main()
