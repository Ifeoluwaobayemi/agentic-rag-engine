from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents import MultiAgentOrchestrator
from app.database import AsyncSessionLocal, init_db
from app.rag import index_document
from app.schemas import (
    AgentQueryResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    QueryRequest,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title="Multi-Agent RAG & Structured Output Engine",
    version="1.0.0",
    lifespan=lifespan,
)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/documents", response_model=DocumentIngestResponse)
async def ingest_document(
    payload: DocumentIngestRequest, db: AsyncSession = Depends(get_db)
):
    count = await index_document(db, payload.title, payload.content, payload.source)
    return DocumentIngestResponse(chunks_indexed=count, status="indexed")


@app.post("/v1/query", response_model=AgentQueryResponse)
async def query_agents(payload: QueryRequest, db: AsyncSession = Depends(get_db)):
    orchestrator = MultiAgentOrchestrator()
    return await orchestrator.run(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        bypass_cache=payload.bypass_cache,
    )
