"""Tests for Member 3's Neo4j setup and query_loan_graph tool."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.setup_neo4j import setup_graph
import tools.graph_tool as graph_tool
from tools.graph_tool import AVAILABLE_LOAN_PRODUCTS, query_loan_graph


class Member3Neo4jTests(unittest.TestCase):
    def test_invalid_inputs_return_contract_errors(self) -> None:
        bad_product = query_loan_graph("Car Loan", "documents")
        self.assertEqual(bad_product["status"], "error")
        self.assertIn("Car Loan", bad_product["message"])
        self.assertEqual(bad_product["available_loan_products"], AVAILABLE_LOAN_PRODUCTS)

        empty_product = query_loan_graph("", "alternatives")
        self.assertEqual(empty_product["status"], "error")
        self.assertEqual(empty_product["available_loan_products"], AVAILABLE_LOAN_PRODUCTS)

        bad_type = query_loan_graph("Personal Loan", "fees")
        self.assertEqual(bad_type["status"], "error")
        self.assertIn("documents", bad_type["message"])

    def test_missing_password_returns_unavailable(self) -> None:
        with patch.object(graph_tool, "load_dotenv", return_value=False), patch.dict(
            os.environ, {"NEO4J_PASSWORD": ""}, clear=False
        ):
            res = query_loan_graph("Personal Loan", "documents")
            self.assertEqual(res, {"status": "error", "message": "Graph database unavailable"})

    def test_valid_queries_and_case_normalization_with_mock_driver(self) -> None:
        mock_session = MagicMock()
        mock_session.run.return_value = [
            {"item": "National ID", "detail": None},
            {"item": "Salary Statement", "detail": None},
        ]
        mock_driver = MagicMock()
        mock_driver.__enter__.return_value = mock_driver
        mock_driver.session.return_value.__enter__.return_value = mock_session

        with patch.object(graph_tool, "load_dotenv", return_value=False), patch.dict(
            os.environ, {"NEO4J_PASSWORD": "secret"}, clear=False
        ), patch.object(graph_tool.GraphDatabase, "driver", return_value=mock_driver):
            res = query_loan_graph("  personal loan ", "DOCUMENTS")

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["loan_product"], "Personal Loan")
        self.assertEqual(res["question_type"], "documents")
        self.assertEqual(len(res["results"]), 2)
        self.assertEqual(res["results"][0], {"item": "National ID", "detail": None})
        mock_session.run.assert_called_once()

    def test_setup_graph_uses_parameterized_merge(self) -> None:
        mock_tx = MagicMock()
        setup_graph(mock_tx)
        self.assertGreater(mock_tx.run.call_count, 20)
        for call in mock_tx.run.call_args_list:
            cypher = call.args[0]
            self.assertIn("MERGE", cypher)


if __name__ == "__main__":
    unittest.main()
