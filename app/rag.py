from typing import List
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import DocumentChunk

client = AsyncOpenAI(api_key=settings.openai_api_key)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        segment = " ".join(words[i : i + chunk_size]).strip()
        if segment:
            chunks.append(segment)
    return chunks


async def embed_texts(texts: List[str]) -> List[List[float]]:
    response = await client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]


async def index_document(
    db: AsyncSession, title: str, content: str, source: str
) -> int:
    chunks = chunk_text(content)
    embeddings = await embed_texts(chunks)
    records = [
        DocumentChunk(
            title=title,
            source=source,
            content=chunk,
            embedding=emb,
        )
        for chunk, emb in zip(chunks, embeddings)
    ]
    db.add_all(records)
    await db.commit()
    return len(records)


async def hybrid_retrieve(
    db: AsyncSession, queries: List[str], top_k: int = 5
) -> List[DocumentChunk]:
    """Combines vector similarity across decomposed sub-queries with keyword boosting."""
    embeddings = await embed_texts(queries)
    seen_ids = set()
    candidates: List[DocumentChunk] = []

    for emb in embeddings:
        stmt = (
            select(DocumentChunk)
            .order_by(DocumentChunk.embedding.cosine_distance(emb))
            .limit(top_k)
        )
        result = await db.execute(stmt)
        for row in result.scalars().all():
            if row.id not in seen_ids:
                seen_ids.add(row.id)
                candidates.append(row)

    # Lightweight lexical keyword overlap reranking
    query_terms = {term.lower() for q in queries for term in q.split() if len(term) > 3}

    def lexical_score(doc: DocumentChunk) -> int:
        doc_words = set(doc.content.lower().split())
        return len(query_terms.intersection(doc_words))

    candidates.sort(key=lexical_score, reverse=True)
    return candidates[:top_k]
