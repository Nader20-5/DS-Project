"""Member 3: query_loan_graph(loan_product, question_type) -> dict (see CONTRACTS.md)."""

import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback
    def load_dotenv() -> bool:
        return False

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover - handled gracefully at runtime
    GraphDatabase = None

AVAILABLE_LOAN_PRODUCTS = [
    "Personal Loan",
    "Secured Loan",
    "SME Business Loan",
    "Education Loan",
]

ALLOWED_QUESTION_TYPES = [
    "documents",
    "requirements",
    "policies",
    "alternatives",
]

CYPHER_QUERIES = {
    "documents": """
        MATCH (l:LoanProduct {name: $loan_product})-[:REQUIRES_DOC]->(d:Document)
        RETURN d.name AS item, null AS detail
        ORDER BY d.name
    """,
    "requirements": """
        MATCH (l:LoanProduct {name: $loan_product})-[:HAS_CONDITION]->(c:EligibilityCondition)
        RETURN c.name AS item, c.description AS detail
        ORDER BY c.name
    """,
    "policies": """
        MATCH (l:LoanProduct {name: $loan_product})-[:GOVERNED_BY]->(p:Policy)
        RETURN p.name AS item, p.summary AS detail
        ORDER BY p.name
    """,
    "alternatives": """
        MATCH (l:LoanProduct {name: $loan_product})-[:ALTERNATIVE_TO]->(a:LoanProduct)
        RETURN a.name AS item, a.description AS detail
        ORDER BY a.name
    """,
}


def query_loan_graph(loan_product: str, question_type: str) -> dict:
    """Query the Neo4j loan knowledge graph for structured facts about a loan product.

    Use this tool for structured facts and relationships: required documents,
    eligibility requirements, governing policies, or alternative loan products.
    Do not use this tool for general lending explanations or risk prediction.

    Args:
        loan_product: One of "Personal Loan", "Secured Loan",
            "SME Business Loan", or "Education Loan".
        question_type: One of "documents", "requirements", "policies",
            or "alternatives".

    Returns:
        A dict matching CONTRACTS.md Section 4 part 3, never raising exceptions.
    """
    normalized_product = (
        next(
            (p for p in AVAILABLE_LOAN_PRODUCTS if p.lower() == loan_product.strip().lower()),
            None,
        )
        if isinstance(loan_product, str)
        else None
    )
    if normalized_product is None:
        return {
            "status": "error",
            "message": f"Unknown loan_product '{loan_product}'.",
            "available_loan_products": AVAILABLE_LOAN_PRODUCTS,
        }

    normalized_question = (
        question_type.strip().lower() if isinstance(question_type, str) else None
    )
    if normalized_question not in ALLOWED_QUESTION_TYPES:
        return {
            "status": "error",
            "message": (
                f"Unknown question_type '{question_type}'. "
                f"Must be one of: {', '.join(ALLOWED_QUESTION_TYPES)}."
            ),
        }

    if GraphDatabase is None:
        return {"status": "error", "message": "Graph database unavailable"}

    try:
        load_dotenv()
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")

        if not password:
            return {"status": "error", "message": "Graph database unavailable"}

        cypher = CYPHER_QUERIES[normalized_question]
        with GraphDatabase.driver(uri, auth=(user, password)) as driver:
            with driver.session() as session:
                records = session.run(cypher, loan_product=normalized_product)
                results = [
                    {"item": record["item"], "detail": record["detail"]}
                    for record in records
                ]

        return {
            "status": "ok",
            "loan_product": normalized_product,
            "question_type": normalized_question,
            "results": results,
        }
    except Exception:
        return {"status": "error", "message": "Graph database unavailable"}
