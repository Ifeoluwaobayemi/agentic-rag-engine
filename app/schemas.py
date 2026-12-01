from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentIngestRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=255)
    content: str = Field(..., min_length=10)
    source: str = Field(default="internal-kb")


class DocumentIngestResponse(BaseModel):
    chunks_indexed: int
    status: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    bypass_cache: bool = False


class ExecutionPlan(BaseModel):
    sub_queries: List[str] = Field(
        ..., description="Decomposed search queries to retrieve complete context."
    )
    reasoning_strategy: str = Field(
        ..., description="Step-by-step synthesis approach."
    )


class Citation(BaseModel):
    chunk_id: int
    title: str
    snippet: str


class VerificationResult(BaseModel):
    is_grounded: bool = Field(
        ..., description="True only if all claims are supported by retrieved context."
    )
    hallucination_score: float = Field(
        ..., ge=0.0, le=1.0, description="0.0 = fully grounded, 1.0 = ungrounded."
    )
    critique: str


class TelemetryMetrics(BaseModel):
    cache_hit: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class AgentQueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    plan: Optional[ExecutionPlan] = None
    verification: VerificationResult
    telemetry: TelemetryMetrics
