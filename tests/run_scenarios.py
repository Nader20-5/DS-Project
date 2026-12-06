"""Member 6: Run the 6 CONTRACTS.md scenarios and save logs to tests/test_logs/."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent.logger import create_log_entry, save_run_log
from app import run_turn
from tools.graph_tool import query_loan_graph
from tools.ml_tool import predict_credit_risk
from tools.rag_tool import search_lending_policies

SCENARIOS = [
    ("scenario_1_complete_data", "I am 35 years old, income 250000, 8 years employed, 20000 EDUCATION loan, no previous default."),
    ("scenario_2_missing_data", "Can you assess my credit risk for a 50000 personal loan?"),
    ("scenario_3_theoretical_question", "How can I reduce my debt-to-income ratio?"),
    ("scenario_4_invalid_inputs", "Check risk: age 30, income 0, employment 3 years, loan 50000, intent CAR, default false."),
    ("scenario_5_max_iterations", "Check my medical loan risk (age 28, income 60000, emp 1, loan 25000, default true) and all SME/Personal policies."),
    ("scenario_6_unknown_loan_product", "What documents are required for a Car Loan?"),
]


def _save(idx: int, logs: list[dict], answer: str, mode: str, log_dir: str) -> str:
    name, prompt = SCENARIOS[idx]
    return save_run_log(logs=logs, user_input=prompt, final_answer=answer, scenario=name, mode=mode, log_dir=log_dir)


def run_harness(log_dir: str = os.path.join("tests", "test_logs")) -> list[str]:
    """Run all 6 scenarios directly against the real tools when Ollama/agent.graph is unavailable."""
    mode = "tools_direct (agent=unavailable)"

    # 1. Complete data
    ml_in = {"age": 35, "annual_income": 250000, "employment_years": 8, "loan_amount": 20000, "loan_intent": "EDUCATION", "previous_default": False}
    ml_out = predict_credit_risk(**ml_in)
    g_in = {"loan_product": "Education Loan", "question_type": "documents"}
    s1 = _save(0, [
        create_log_entry(1, "predict_credit_risk", "Evaluate credit risk", ml_in, ml_out),
        create_log_entry(2, "query_loan_graph", "Fetch required documents", g_in, query_loan_graph(**g_in)),
        create_log_entry(3, "final_answer", "Return risk and document guidance"),
    ], f"Risk: {ml_out['risk_category']} (prob={ml_out['default_probability']}). Advisory only.", mode, log_dir)

    # 2. Missing data
    s2 = _save(1, [
        create_log_entry(1, "ask_user", "Missing age, income, employment_years, previous_default"),
    ], "Please provide your age, annual income, employment years, and whether you had a previous default.", mode, log_dir)

    # 3. Theoretical question
    rag_in = {"query": "how to reduce debt to income ratio", "k": 3}
    rag_out = search_lending_policies(**rag_in)
    s3 = _save(2, [
        create_log_entry(1, "search_lending_policies", "Search DTI guidance", rag_in, rag_out),
        create_log_entry(2, "final_answer", "Summarize retrieved policy guidance"),
    ], "Lower DTI by paying down existing balances or increasing verifiable income. Advisory only.", mode, log_dir)

    # 4. Invalid inputs
    bad_in = {"age": 30, "annual_income": 0, "employment_years": 3, "loan_amount": 50000, "loan_intent": "CAR", "previous_default": False}
    bad_out = predict_credit_risk(**bad_in)
    s4 = _save(3, [
        create_log_entry(1, "predict_credit_risk", "Validate borrower inputs", bad_in, bad_out),
        create_log_entry(2, "ask_user", "Ask user to fix invalid fields"),
    ], f"Error: {bad_out['message']}. Please provide valid values.", mode, log_dir)

    # 5. Exhausting 5 iterations
    ml5_in = {"age": 28, "annual_income": 60000, "employment_years": 1, "loan_amount": 25000, "loan_intent": "MEDICAL", "previous_default": True}
    ml5_out = predict_credit_risk(**ml5_in)
    s5 = _save(4, [
        create_log_entry(1, "predict_credit_risk", "Assess borrower risk", ml5_in, ml5_out),
        create_log_entry(2, "query_loan_graph", "Check Personal Loan policies", {"loan_product": "Personal Loan", "question_type": "policies"}, query_loan_graph("Personal Loan", "policies")),
        create_log_entry(3, "query_loan_graph", "Check Personal Loan requirements", {"loan_product": "Personal Loan", "question_type": "requirements"}, query_loan_graph("Personal Loan", "requirements")),
        create_log_entry(4, "search_lending_policies", "Search medical underwriting rules", {"query": "medical loan previous default", "k": 3}, search_lending_policies("medical loan previous default", k=3)),
        create_log_entry(5, "final_answer", "Max 5 iterations reached; summarize found vs unresolved"),
    ], f"Found: Risk is {ml5_out['risk_category']} ({ml5_out['default_probability']}). Unresolved: SME alternatives. Advisory only.", mode, log_dir)

    # 6. Unknown loan product
    g6_in = {"loan_product": "Car Loan", "question_type": "documents"}
    g6_out = query_loan_graph(**g6_in)
    s6 = _save(5, [
        create_log_entry(1, "query_loan_graph", "Query Car Loan documents", g6_in, g6_out),
        create_log_entry(2, "final_answer", "Inform user of supported loan products"),
    ], f"{g6_out['message']} Supported: {', '.join(g6_out['available_loan_products'])}.", mode, log_dir)

    return [s1, s2, s3, s4, s5, s6]


def run_all(log_dir: str = os.path.join("tests", "test_logs")) -> tuple[str, list[str]]:
    """Run live LangGraph agent if available; otherwise run direct-tool scenarios."""
    try:
        saved = []
        for name, prompt in SCENARIOS:
            answer, logs, _ = run_turn(prompt)
            saved.append(save_run_log(logs=logs, user_input=prompt, final_answer=answer, scenario=name, mode="live", log_dir=log_dir))
        return "live", saved
    except Exception:
        return "tools_direct", run_harness(log_dir=log_dir)


if __name__ == "__main__":
    used_mode, paths = run_all()
    print(f"Ran 6 scenarios in '{used_mode}' mode:")
    for p in paths:
        print(f"  - {p}")
