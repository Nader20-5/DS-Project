"""Member 6: Run the 6 CONTRACTS.md test scenarios and save logs to tests/test_logs/."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent.logger import create_log_entry, save_run_log
from app import run_turn
from tools.ml_tool import predict_credit_risk


SCENARIOS = [
    (
        "scenario_1_complete_data",
        "I am 35 years old, income 250000, 8 years employed, 20000 EDUCATION loan, no previous default.",
    ),
    (
        "scenario_2_missing_data",
        "Can you assess my credit risk for a 50000 personal loan?",
    ),
    (
        "scenario_3_theoretical_question",
        "How can I reduce my debt-to-income ratio?",
    ),
    (
        "scenario_4_invalid_inputs",
        "Check risk: age 30, income 0, employment 3 years, loan 50000, intent CAR, default false.",
    ),
    (
        "scenario_5_max_iterations",
        "Check my medical loan risk (age 28, income 60000, emp 1, loan 25000, default true) and all SME/Personal policies and alternatives.",
    ),
    (
        "scenario_6_unknown_loan_product",
        "What documents are required for a Car Loan?",
    ),
]


def run_harness(log_dir: str = os.path.join("tests", "test_logs")) -> list[str]:
    """Run all 6 scenarios using real ml_tool + contract stubs for unbuilt modules."""
    saved = []

    # 1. Complete data (real ML tool + graph stub)
    ml_in_1 = {
        "age": 35,
        "annual_income": 250000,
        "employment_years": 8,
        "loan_amount": 20000,
        "loan_intent": "EDUCATION",
        "previous_default": False,
    }
    ml_out_1 = predict_credit_risk(**ml_in_1)
    saved.append(
        save_run_log(
            logs=[
                create_log_entry(1, "predict_credit_risk", "Evaluate borrower credit risk", ml_in_1, ml_out_1),
                create_log_entry(
                    2,
                    "query_loan_graph",
                    "Get required documents",
                    {"loan_product": "Education Loan", "question_type": "documents"},
                    {
                        "status": "ok",
                        "loan_product": "Education Loan",
                        "question_type": "documents",
                        "results": [{"item": "National ID", "detail": None}],
                    },
                ),
                create_log_entry(3, "final_answer", "Return risk and document list"),
            ],
            user_input=SCENARIOS[0][1],
            final_answer=f"Risk: {ml_out_1['risk_category']} (prob={ml_out_1['default_probability']}). Advisory only.",
            scenario=SCENARIOS[0][0],
            mode="harness (ml_tool=real, rag/graph/agent=stub)",
            log_dir=log_dir,
        )
    )

    # 2. Missing data
    saved.append(
        save_run_log(
            logs=[create_log_entry(1, "ask_user", "Missing age, income, employment_years, previous_default")],
            user_input=SCENARIOS[1][1],
            final_answer="Please provide your age, annual income, employment years, and whether you had a previous default.",
            scenario=SCENARIOS[1][0],
            mode="harness (agent=stub)",
            log_dir=log_dir,
        )
    )

    # 3. Theoretical question (RAG stub)
    saved.append(
        save_run_log(
            logs=[
                create_log_entry(
                    1,
                    "search_lending_policies",
                    "Search DTI reduction guidance",
                    {"query": "how to reduce debt to income ratio", "k": 3},
                    {
                        "status": "ok",
                        "query": "how to reduce debt to income ratio",
                        "results": [{"text": "Pay down existing debt or increase verifiable income.", "source": "dti_explained.txt", "score": 0.86}],
                    },
                ),
                create_log_entry(2, "final_answer", "Summarize policy guidance"),
            ],
            user_input=SCENARIOS[2][1],
            final_answer="You can lower DTI by paying down existing balances or increasing verifiable income. Advisory only.",
            scenario=SCENARIOS[2][0],
            mode="harness (rag/agent=stub)",
            log_dir=log_dir,
        )
    )

    # 4. Invalid inputs (real ML validation error)
    bad_in = {
        "age": 30,
        "annual_income": 0,
        "employment_years": 3,
        "loan_amount": 50000,
        "loan_intent": "CAR",
        "previous_default": False,
    }
    bad_out = predict_credit_risk(**bad_in)
    saved.append(
        save_run_log(
            logs=[
                create_log_entry(1, "predict_credit_risk", "Validate inputs", bad_in, bad_out),
                create_log_entry(2, "ask_user", "Ask user to fix invalid fields"),
            ],
            user_input=SCENARIOS[3][1],
            final_answer=f"Error: {bad_out['message']}. Please provide valid values.",
            scenario=SCENARIOS[3][0],
            mode="harness (ml_tool=real, agent=stub)",
            log_dir=log_dir,
        )
    )

    # 5. Exhausting 5 iterations
    ml_in_5 = {
        "age": 28,
        "annual_income": 60000,
        "employment_years": 1,
        "loan_amount": 25000,
        "loan_intent": "MEDICAL",
        "previous_default": True,
    }
    ml_out_5 = predict_credit_risk(**ml_in_5)
    saved.append(
        save_run_log(
            logs=[
                create_log_entry(1, "predict_credit_risk", "Assess borrower risk", ml_in_5, ml_out_5),
                create_log_entry(2, "query_loan_graph", "Check Personal Loan policies", {"loan_product": "Personal Loan", "question_type": "policies"}, {"status": "ok", "loan_product": "Personal Loan", "question_type": "policies", "results": []}),
                create_log_entry(3, "query_loan_graph", "Check Personal Loan requirements", {"loan_product": "Personal Loan", "question_type": "requirements"}, {"status": "ok", "loan_product": "Personal Loan", "question_type": "requirements", "results": []}),
                create_log_entry(4, "search_lending_policies", "Search medical underwriting rules", {"query": "medical loan previous default", "k": 3}, {"status": "ok", "query": "medical loan previous default", "results": []}),
                create_log_entry(5, "final_answer", "Max 5 iterations reached; summarize found vs unresolved"),
            ],
            user_input=SCENARIOS[4][1],
            final_answer=f"Found: Risk is {ml_out_5['risk_category']} ({ml_out_5['default_probability']}). Unresolved: SME alternatives. Advisory only.",
            scenario=SCENARIOS[4][0],
            mode="harness (ml_tool=real, rag/graph/agent=stub)",
            log_dir=log_dir,
        )
    )

    # 6. Unknown loan product (Graph error)
    saved.append(
        save_run_log(
            logs=[
                create_log_entry(
                    1,
                    "query_loan_graph",
                    "Query Car Loan documents",
                    {"loan_product": "Car Loan", "question_type": "documents"},
                    {
                        "status": "error",
                        "message": "Unknown loan_product 'Car Loan'.",
                        "available_loan_products": ["Personal Loan", "Secured Loan", "SME Business Loan", "Education Loan"],
                    },
                ),
                create_log_entry(2, "final_answer", "Report available loan products"),
            ],
            user_input=SCENARIOS[5][1],
            final_answer="Car Loan is not available. Supported: Personal Loan, Secured Loan, SME Business Loan, Education Loan.",
            scenario=SCENARIOS[5][0],
            mode="harness (graph/agent=stub)",
            log_dir=log_dir,
        )
    )

    return saved


def run_all(log_dir: str = os.path.join("tests", "test_logs")) -> tuple[str, list[str]]:
    """Run live agent if ready; otherwise fall back to harness mode."""
    try:
        saved = []
        for scenario_name, prompt in SCENARIOS:
            answer, logs, _ = run_turn(prompt)
            saved.append(
                save_run_log(
                    logs=logs,
                    user_input=prompt,
                    final_answer=answer,
                    scenario=scenario_name,
                    mode="live",
                    log_dir=log_dir,
                )
            )
        return "live", saved
    except Exception:
        return "harness", run_harness(log_dir=log_dir)


if __name__ == "__main__":
    used_mode, paths = run_all()
    print(f"Ran 6 scenarios in '{used_mode}' mode:")
    for p in paths:
        print(f"  - {p}")
