# Credit Risk Assessment Assistant

An advisory **Credit Risk Assessment Assistant** built with **LangGraph** and three independent tools defined in [`CONTRACTS.md`](CONTRACTS.md):

1. **ML Risk Classifier (`predict_credit_risk`)** — scikit-learn `Pipeline` (`OneHotEncoder` + `RandomForestClassifier`) trained on `data/credit_risk_dataset.csv`.
2. **Policy RAG Search (`search_lending_policies`)** — semantic search over lending policy documents stored in **ChromaDB**.
3. **Loan Knowledge Graph (`query_loan_graph`)** — parameterized Cypher queries over **Neo4j** (`LoanProduct`, `EligibilityCondition`, `Document`, `Policy`).

> **Disclaimer:** This assistant provides advisory risk estimates and policy guidance only and does not constitute a formal lending decision.

---

## Architecture

```mermaid
flowchart TD
    User["User (CLI: app.py)"] -->|"Query / Follow-up"| State["AgentState (messages, iteration, tool_logs)"]
    State --> LLM["LLM Node (agent/graph.py + agent/prompts.py)"]

    LLM -->|"iteration >= 5"| ForceFinal["Force Final Answer (Found vs Unresolved)"]
    LLM -->|"No tool call (ask_user / final_answer)"| Logger["Run Logger (agent/logger.py)"]
    LLM -->|"Tool call"| Router{"Tool Node (try/except -> JSON)"}

    Router -->|"predict_credit_risk"| ML["ML Tool (tools/ml_tool.py -> artifacts/model.joblib)"]
    Router -->|"search_lending_policies"| RAG["RAG Tool (tools/rag_tool.py -> artifacts/chroma_db/)"]
    Router -->|"query_loan_graph"| Graph["Graph Tool (tools/graph_tool.py -> Neo4j)"]

    ML -->|"JSON result + Log Entry"| StateLoop["iteration += 1, append tool_logs"]
    RAG -->|"JSON result + Log Entry"| StateLoop
    Graph -->|"JSON result + Log Entry"| StateLoop
    StateLoop --> LLM

    ForceFinal --> Logger
    Logger -->|"Save JSON run"| Logs[("tests/test_logs/*.json")]
    Logger -->|"Formatted response"| User
```

### How the Agent Loop Works
1. **Input & State (`agent/state.py`):** Every conversation turn initializes/updates `AgentState` (`messages`, `iteration` starting at `0`, and `tool_logs`).
2. **LLM Node (`agent/graph.py` + `agent/prompts.py`):** Decides whether to ask the user for missing fields (`ask_user`), invoke one of the three tools, or deliver a `final_answer`.
3. **Tool Node (`agent/graph.py`):** Executes the selected tool inside `try/except`, normalizes any exception into `{"status": "error", "message": ...}`, and appends a Section-4 `Log Entry` via `agent/logger.py`.
4. **Iteration Cap (Max 5):** When `iteration` reaches `5`, the graph forces a final summary stating what was found and what remains unresolved.
5. **Run Persistence (`agent/logger.py`):** Saves each run's `tool_logs` and final response as JSON in `tests/test_logs/`.

---

## Project Structure

```text
DS-Project/
├── app.py                     # CLI interface (interactive & --query modes)
├── CONTRACTS.md               # API & agent contracts for all 6 team members
├── requirements.txt           # Python dependencies
├── .env.example               # Required environment variables template
├── agent/
│   ├── state.py               # AgentState TypedDict (messages, iteration, tool_logs)
│   ├── prompts.py             # System prompt & tool descriptions
│   ├── graph.py               # LangGraph LLM node, Tool node, conditional edges
│   └── logger.py              # Per-iteration Log Entry builder, validator & JSON saver
├── tools/
│   ├── ml_tool.py             # predict_credit_risk(...) -> dict
│   ├── rag_tool.py            # search_lending_policies(query, k) -> dict
│   └── graph_tool.py          # query_loan_graph(loan_product, question_type) -> dict
├── scripts/
│   ├── train_model.py         # Cleans dataset, trains RF pipeline, saves model.joblib
│   ├── build_chroma.py        # Chunks & embeds data/policies/ into artifacts/chroma_db/
│   └── setup_neo4j.py         # Idempotent Neo4j graph setup using MERGE
├── data/
│   ├── credit_risk_dataset.csv
│   └── policies/              # Lending policy text files for RAG
├── artifacts/
│   ├── model.joblib           # Trained credit risk RandomForest pipeline
│   └── chroma_db/             # Local ChromaDB vector store (gitignored)
└── tests/
    ├── test_scenarios.py      # Unit & contract tests for logger, CLI, ML tool, scenarios
    ├── run_scenarios.py       # Runs the 6 contract scenarios and writes tests/test_logs/
    └── test_logs/             # Saved JSON run logs per scenario
```

---

## Setup

1. **Create and activate a virtual environment**
   - Linux / macOS:
     ```bash
     python -m venv .venv && source .venv/bin/activate
     ```
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables**
   Copy `.env.example` to `.env` and fill in your values:
   ```env
   LLM_API_KEY=your_key_here
   LLM_MODEL=your_model_name
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_password
   ```

---

## Build Artifacts & Run Order

```bash
# 1. Train the ML risk model -> artifacts/model.joblib
python scripts/train_model.py

# 2. Build the ChromaDB policy index -> artifacts/chroma_db/
python scripts/build_chroma.py

# 3. Populate the Neo4j loan knowledge graph
python scripts/setup_neo4j.py

# 4. Launch the interactive CLI assistant
python app.py
```

### CLI Options (`app.py`)
- Interactive mode: `python app.py`
- Single query mode: `python app.py --query "Can I qualify for a Personal Loan?"`

---

## Logging Format (`CONTRACTS.md` Section 4)

Every iteration produces a Log Entry stored in `tests/test_logs/*.json`:

```json
{
  "iteration": 2,
  "reasoning": "optional short text",
  "action": "predict_credit_risk",
  "tool_input": {"loan_amount": 150000},
  "tool_output": {"status": "ok", "risk_category": "Low"},
  "timestamp": "2026-11-28T15:00:00+02:00"
}
```

- `action` must be one of: `predict_credit_risk`, `search_lending_policies`, `query_loan_graph`, `ask_user`, `final_answer`.
- For `ask_user` and `final_answer`, `tool_input` and `tool_output` are always `null`.

---

## Test Scenarios & Logs

Six contract scenarios are covered by `tests/run_scenarios.py` and `tests/test_scenarios.py`:

| # | Scenario | Expected Behavior | Output Log |
|---|---|---|---|
| 1 | Complete data | Calls `predict_credit_risk` (and relevant tools) → `final_answer` | `tests/test_logs/scenario_1_complete_data.json` |
| 2 | Missing data | Asks user for missing required inputs (`ask_user`) | `tests/test_logs/scenario_2_missing_data.json` |
| 3 | Theoretical question | Calls `search_lending_policies` → `final_answer` | `tests/test_logs/scenario_3_theoretical_question.json` |
| 4 | Invalid inputs | Tool returns `status: "error"` with corrective guidance | `tests/test_logs/scenario_4_invalid_inputs.json` |
| 5 | Max 5 iterations | Hits iteration 5 limit → forced `final_answer` | `tests/test_logs/scenario_5_max_iterations.json` |
| 6 | Unknown loan product | `query_loan_graph` returns `available_loan_products` error | `tests/test_logs/scenario_6_unknown_loan_product.json` |

Run the test suite and scenario log generator:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
python tests/run_scenarios.py
```
