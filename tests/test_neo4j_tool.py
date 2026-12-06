"""Standalone test script for Member 3's Neo4j tool (tools/graph_tool.py).

Purpose:
    Verifies that query_loan_graph() follows the API Contract in CONTRACTS.md
    on valid loan products/question types and handles invalid inputs gracefully
    without raising exceptions. Run directly with:
        python tests/test_neo4j_tool.py
"""

import json
from pathlib import Path
import sys

# Ensure project root is on sys.path when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.graph_tool import query_loan_graph  # noqa: E402

TEST_CASES = [
    # Valid inputs covering all 4 loan products and all 4 question types
    ("Personal Loan", "documents"),
    ("Personal Loan", "requirements"),
    ("Personal Loan", "policies"),
    ("Personal Loan", "alternatives"),
    ("Secured Loan", "requirements"),
    ("SME Business Loan", "documents"),
    ("Education Loan", "policies"),
    # Invalid inputs (must return status="error", never raise)
    ("Car Loan", "documents"),
    ("Personal Loan", "fees"),
    ("", "alternatives"),
]


def main() -> None:
    for loan_product, question_type in TEST_CASES:
        result = query_loan_graph(loan_product, question_type)
        print(f"{loan_product!r}, {question_type!r} -> {json.dumps(result)}")


if __name__ == "__main__":
    main()
