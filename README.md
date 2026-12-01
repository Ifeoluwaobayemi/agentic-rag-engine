# Multi-Agent RAG & Structured Output Engine

Production-grade Retrieval-Augmented Generation (RAG) and multi-agent orchestration service built with **FastAPI**, **PostgreSQL (`pgvector`)**, **Redis**, and **Pydantic v2 Structured Outputs**.

## Architecture

```mermaid
flowchart LR
    Client[Client Request] --> Cache{Redis Cache}
    Cache -- Hit --> FastResp[Sub-15ms Response]
    Cache -- Miss --> Planner[Planner Agent]
    Planner --> HybridRAG[Hybrid Retrieval: pgvector + Lexical Rerank]
    HybridRAG --> Executor[Executor Agent: Structured Citations]
    Executor --> Verifier[Verifier / Critic Agent]
    Verifier -- Hallucination > 0.35 --> Executor
    Verifier -- Grounded --> StoreCache[Write Redis + Telemetry]
    StoreCache --> FinalResp[JSON Response]
```

## Key Engineering Capabilities
- **Planner -> Executor -> Verifier Loop:** Decomposes complex queries, enforces strict Pydantic structured outputs, and runs an automated critic loop that self-corrects ungrounded claims.
- **Hybrid Retrieval & Token Governance:** Combines `pgvector` cosine similarity with lexical keyword overlap reranking under a configurable context token budget.
- **Cost & Latency Telemetry:** Tracks prompt/completion token usage, USD cost per request, and Redis cache hits on every response.
- **Automated Evaluation Suite:** Includes `eval/run_eval.py` to benchmark grounding, hallucination scores, and abstention behavior.

## Quickstart

```bash
cp .env.example .env
# Add your OPENAI_API_KEY in .env
docker compose up --build -d
```

Open interactive API docs at `http://localhost:8000/docs` or run the evaluation harness:

```bash
python eval/run_eval.py
```
