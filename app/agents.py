import time
from openai import AsyncOpenAI
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache import get_cached_response, set_cached_response
from app.config import settings
from app.rag import hybrid_retrieve
from app.schemas import (
    AgentQueryResponse,
    Citation,
    ExecutionPlan,
    TelemetryMetrics,
    VerificationResult,
)

client = AsyncOpenAI(api_key=settings.openai_api_key)

# Approximate gpt-4o-mini token pricing (USD per 1M tokens)
INPUT_COST_PER_M = 0.15
OUTPUT_COST_PER_M = 0.60


class ExecutorOutput(BaseModel):
    answer: str
    cited_chunk_ids: list[int]


class MultiAgentOrchestrator:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _track_usage(self, usage) -> None:
        if usage:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0)
            self.completion_tokens += getattr(usage, "completion_tokens", 0)

    def _estimate_cost(self) -> float:
        cost = (self.prompt_tokens / 1_000_000) * INPUT_COST_PER_M + (
            self.completion_tokens / 1_000_000
        ) * OUTPUT_COST_PER_M
        return round(cost, 6)

    async def _plan(self, query: str) -> ExecutionPlan:
        completion = await client.beta.chat.completions.parse(
            model=settings.planner_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a query planner. Break complex user questions into 1-3 "
                        "focused search sub-queries and define a concise synthesis strategy."
                    ),
                },
                {"role": "user", "content": query},
            ],
            response_format=ExecutionPlan,
            temperature=0.0,
        )
        self._track_usage(completion.usage)
        return completion.choices[0].message.parsed

    async def _execute(self, query: str, context_block: str) -> ExecutorOutput:
        completion = await client.beta.chat.completions.parse(
            model=settings.executor_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user query strictly using the provided context chunks. "
                        "Cite exact chunk IDs used. If the context lacks the answer, state "
                        "explicitly what is missing without fabricating details."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {query}",
                },
            ],
            response_format=ExecutorOutput,
            temperature=0.1,
        )
        self._track_usage(completion.usage)
        return completion.choices[0].message.parsed

    async def _verify(
        self, query: str, context_block: str, draft_answer: str
    ) -> VerificationResult:
        completion = await client.beta.chat.completions.parse(
            model=settings.verifier_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict hallucination critic. Verify whether every claim "
                        "in the draft answer is directly supported by the context chunks."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Context:\n{context_block}\n\n"
                        f"Draft Answer:\n{draft_answer}"
                    ),
                },
            ],
            response_format=VerificationResult,
            temperature=0.0,
        )
        self._track_usage(completion.usage)
        return completion.choices[0].message.parsed

    async def run(
        self, db: AsyncSession, query: str, top_k: int = 5, bypass_cache: bool = False
    ) -> AgentQueryResponse:
        start = time.perf_counter()

        if not bypass_cache:
            cached = await get_cached_response(query, top_k)
            if cached:
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                cached["telemetry"] = TelemetryMetrics(
                    cache_hit=True,
                    latency_ms=elapsed_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                ).model_dump()
                return AgentQueryResponse(**cached)

        # 1. Planner
        plan = await self._plan(query)

        # 2. Hybrid Retrieval with token budget enforcement
        chunks = await hybrid_retrieve(db, plan.sub_queries or [query], top_k=top_k)
        if not chunks:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return AgentQueryResponse(
                answer="No indexed documents matched your query. Please ingest knowledge base documents first.",
                citations=[],
                plan=plan,
                verification=VerificationResult(
                    is_grounded=True,
                    hallucination_score=0.0,
                    critique="No context available; abstained safely.",
                ),
                telemetry=TelemetryMetrics(
                    cache_hit=False,
                    latency_ms=elapsed_ms,
                    prompt_tokens=self.prompt_tokens,
                    completion_tokens=self.completion_tokens,
                    estimated_cost_usd=self._estimate_cost(),
                ),
            )

        context_lines = []
        char_budget = settings.max_context_tokens * 4
        used_chars = 0
        chunk_map = {}

        for c in chunks:
            entry = f"[Chunk {c.id} | {c.title}]: {c.content}"
            if used_chars + len(entry) > char_budget:
                break
            context_lines.append(entry)
            used_chars += len(entry)
            chunk_map[c.id] = c

        context_block = "\n\n".join(context_lines)

        # 3. Executor
        draft = await self._execute(query, context_block)

        # 4. Verifier / Critic
        verification = await self._verify(query, context_block, draft.answer)

        # Self-correction retry if hallucination detected
        final_answer = draft.answer
        if not verification.is_grounded or verification.hallucination_score > 0.35:
            correction = await self._execute(
                f"{query}\n\nNote from verifier: {verification.critique}. "
                "Revise your answer to remove any unsupported statements.",
                context_block,
            )
            final_answer = correction.answer
            verification = await self._verify(query, context_block, final_answer)

        citations = [
            Citation(
                chunk_id=cid,
                title=chunk_map[cid].title,
                snippet=chunk_map[cid].content[:180] + "...",
            )
            for cid in draft.cited_chunk_ids
            if cid in chunk_map
        ]

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response = AgentQueryResponse(
            answer=final_answer,
            citations=citations,
            plan=plan,
            verification=verification,
            telemetry=TelemetryMetrics(
                cache_hit=False,
                latency_ms=elapsed_ms,
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                estimated_cost_usd=self._estimate_cost(),
            ),
        )

        await set_cached_response(query, top_k, response.model_dump())
        return response
