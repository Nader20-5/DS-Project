"""Member 3: build the loan knowledge graph in Neo4j using MERGE (idempotent)."""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

LOAN_PRODUCTS = [
    {
        "name": "Personal Loan",
        "description": "Unsecured installment loan for personal expenses, debt consolidation, or emergencies.",
    },
    {
        "name": "Secured Loan",
        "description": "Loan backed by collateral (property, deposit, or asset) with lower interest rates and higher limits.",
    },
    {
        "name": "SME Business Loan",
        "description": "Financing for small and medium enterprises to support working capital or expansion.",
    },
    {
        "name": "Education Loan",
        "description": "Financing dedicated to university tuition, academic fees, and study expenses.",
    },
]

DOCUMENTS = {
    "Personal Loan": [
        "National ID",
        "Salary Statement",
        "Bank Statements (3 months)",
    ],
    "Secured Loan": [
        "National ID",
        "Salary Statement",
        "Collateral Valuation Report",
        "Property or Asset Ownership Deed",
    ],
    "SME Business Loan": [
        "National ID",
        "Commercial Registration",
        "Tax Card",
        "Audited Financial Statements (2 years)",
        "Business Plan",
    ],
    "Education Loan": [
        "National ID",
        "University Acceptance Letter",
        "Tuition Fee Invoice",
        "Sponsor Income Proof",
    ],
}

CONDITIONS = {
    "Personal Loan": [
        ("Minimum Age", "Applicant must be between 21 and 60 years old."),
        ("Minimum Income", "Minimum annual income of 60,000."),
        ("Employment Stability", "At least 1 year of continuous employment."),
        ("DTI Limit", "Total debt-to-income ratio must not exceed 40%."),
    ],
    "Secured Loan": [
        ("Minimum Age", "Applicant must be between 21 and 65 years old."),
        ("Collateral Coverage", "Pledged collateral value must cover at least 120% of the loan amount."),
        ("DTI Limit", "Total debt-to-income ratio must not exceed 50%."),
    ],
    "SME Business Loan": [
        ("Business Operating History", "Business must be registered and operating for at least 2 years."),
        ("Annual Revenue Threshold", "Minimum annual business revenue of 250,000."),
        ("Clean Credit History", "No unresolved defaults in the past 3 years."),
    ],
    "Education Loan": [
        ("Minimum Age", "Applicant must be at least 18 years old."),
        ("Enrollment Verification", "Confirmed admission to an accredited educational institution."),
        ("Co-signer Requirement", "A creditworthy co-signer or sponsor is required if the applicant has no income."),
    ],
}

POLICIES = {
    "Personal Loan": [
        (
            "Unsecured Lending Policy",
            "Unsecured personal credit is capped at 5x annual income with a maximum repayment tenure of 5 years.",
        ),
        (
            "Early Repayment Policy",
            "Early settlement is allowed after 6 months subject to a 1% early-repayment fee.",
        ),
    ],
    "Secured Loan": [
        (
            "Collateral Valuation Policy",
            "Independent collateral appraisal is required before disbursement; loan-to-value must not exceed 80%.",
        ),
        (
            "Early Repayment Policy",
            "Partial or full prepayment is permitted with reduced penalty after 12 months.",
        ),
    ],
    "SME Business Loan": [
        (
            "SME Risk Assessment Policy",
            "Debt service coverage ratio must be at least 1.25x with quarterly financial reporting.",
        ),
        (
            "Collateral & Guarantee Policy",
            "Personal guarantee from majority owners is required for facilities above 200,000.",
        ),
    ],
    "Education Loan": [
        (
            "Grace Period Policy",
            "Principal repayment is deferred until 6 months after graduation; interest-only payments apply during study.",
        ),
        (
            "Disbursement Policy",
            "Loan funds are disbursed directly to the educational institution per academic term.",
        ),
    ],
}

ALTERNATIVES = [
    ("Personal Loan", "Secured Loan"),
    ("Personal Loan", "Education Loan"),
    ("Secured Loan", "Personal Loan"),
    ("SME Business Loan", "Secured Loan"),
    ("Education Loan", "Personal Loan"),
]


def setup_graph(tx) -> None:
    """Create LoanProduct, Document, EligibilityCondition, Policy nodes and relationships idempotently."""
    for product in LOAN_PRODUCTS:
        tx.run(
            """
            MERGE (l:LoanProduct {name: $name})
            SET l.description = $description
            """,
            name=product["name"],
            description=product["description"],
        )

    for loan_name, docs in DOCUMENTS.items():
        for doc_name in docs:
            tx.run(
                """
                MATCH (l:LoanProduct {name: $loan_name})
                MERGE (d:Document {name: $doc_name})
                MERGE (l)-[:REQUIRES_DOC]->(d)
                """,
                loan_name=loan_name,
                doc_name=doc_name,
            )

    for loan_name, conds in CONDITIONS.items():
        for cond_name, cond_desc in conds:
            tx.run(
                """
                MATCH (l:LoanProduct {name: $loan_name})
                MERGE (c:EligibilityCondition {name: $cond_name, loan_product: $loan_name})
                SET c.description = $cond_desc
                MERGE (l)-[:HAS_CONDITION]->(c)
                """,
                loan_name=loan_name,
                cond_name=cond_name,
                cond_desc=cond_desc,
            )

    for loan_name, pols in POLICIES.items():
        for pol_name, pol_summary in pols:
            tx.run(
                """
                MATCH (l:LoanProduct {name: $loan_name})
                MERGE (p:Policy {name: $pol_name, loan_product: $loan_name})
                SET p.summary = $pol_summary
                MERGE (l)-[:GOVERNED_BY]->(p)
                """,
                loan_name=loan_name,
                pol_name=pol_name,
                pol_summary=pol_summary,
            )

    for source_loan, alt_loan in ALTERNATIVES:
        tx.run(
            """
            MATCH (l:LoanProduct {name: $source_loan})
            MATCH (a:LoanProduct {name: $alt_loan})
            MERGE (l)-[:ALTERNATIVE_TO]->(a)
            """,
            source_loan=source_loan,
            alt_loan=alt_loan,
        )


def main() -> None:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    if not password:
        raise RuntimeError("NEO4J_PASSWORD is not set. Copy .env.example to .env and set NEO4J_PASSWORD.")

    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        with driver.session() as session:
            session.execute_write(setup_graph)

    print("Neo4j loan knowledge graph initialized successfully.")


if __name__ == "__main__":
    main()
