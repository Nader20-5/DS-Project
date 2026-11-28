# Credit Risk Assessment Assistant

LangGraph agent with three tools: ML classifier, ChromaDB (RAG), Neo4j (graph).

## Setup
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in the values.

## Run order
1. `python scripts/train_model.py`
2. `python scripts/build_chroma.py`
3. `python scripts/setup_neo4j.py`
4. `python app.py`

## Architecture
(TODO: add diagram)

## Test logs
See `tests/test_logs/`.
