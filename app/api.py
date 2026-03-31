"""FastAPI application with endpoints for ingestion, querying, and evaluation.

Endpoints
---------
POST /ingest      -- Upload and ingest a document (PDF, TXT, MD, DOCX).
POST /query       -- Ask a question and receive an answer with citations.
POST /evaluate    -- Run RAGAS-style evaluation on test queries.
GET  /health      -- Health check.
GET  /collections -- List Qdrant collections.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunker import RecursiveChunker
from app.config import settings
from app.document_loader import SUPPORTED_EXTENSIONS, load_document
from app.embeddings import EmbeddingService
from app.evaluation import RAGEvaluator
from app.rag_pipeline import RAGPipeline
from app.reranker import Reranker
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# App & shared state
# ------------------------------------------------------------------

app = FastAPI(
    title="Advanced RAG Chatbot API",
    description="Production-ready RAG with hybrid search, re-ranking, and evaluation.",
    version="1.0.0",
)

embedding_service = EmbeddingService()
vector_store = VectorStore(embedding_service=embedding_service)
reranker = Reranker()
pipeline = RAGPipeline(vector_store=vector_store, reranker=reranker)
evaluator = RAGEvaluator()


# ------------------------------------------------------------------
# Request / Response schemas
# ------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user question.")
    collection_name: str = Field(default=settings.default_collection)
    top_k: int = Field(default=settings.top_k, ge=1, le=100)
    top_k_reranked: int = Field(default=settings.top_k_reranked, ge=1, le=50)
    use_reranker: bool = Field(default=settings.use_reranker)


class CitationOut(BaseModel):
    text: str
    source: str
    page: Optional[int] = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationOut]
    metadata: Dict[str, Any]


class EvalTestCase(BaseModel):
    question: str
    ground_truth: Optional[str] = None


class EvalRequest(BaseModel):
    test_cases: List[EvalTestCase]
    collection_name: str = Field(default=settings.default_collection)


class EvalResultOut(BaseModel):
    question: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    overall: float


class EvalResponse(BaseModel):
    results: List[EvalResultOut]
    average_overall: float


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    reranker_available: bool


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Service health check."""
    qdrant_ok = False
    try:
        vector_store.list_collections()
        qdrant_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if qdrant_ok else "degraded",
        qdrant_connected=qdrant_ok,
        reranker_available=reranker.is_available,
    )


@app.get("/collections")
async def list_collections() -> Dict[str, List[str]]:
    """List all Qdrant collections."""
    try:
        names = vector_store.list_collections()
        return {"collections": names}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    collection_name: str = settings.default_collection,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> Dict[str, Any]:
    """Upload and ingest a document into the vector store."""
    filename = file.filename or "upload"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    try:
        documents = load_document(file.file, filename=filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}")

    chunker = RecursiveChunker(chunk_size=chunk_size, overlap=chunk_overlap)
    all_chunks = []
    all_metadatas = []

    for doc in documents:
        chunks = chunker.chunk(doc.text, metadata=doc.metadata)
        for chunk in chunks:
            all_chunks.append(chunk.text)
            all_metadatas.append(chunk.metadata)

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No text content extracted from document.")

    ids = vector_store.add_documents(
        texts=all_chunks,
        metadatas=all_metadatas,
        collection_name=collection_name,
    )

    return {
        "status": "success",
        "filename": filename,
        "num_documents": len(documents),
        "num_chunks": len(all_chunks),
        "collection": collection_name,
        "chunk_ids": ids[:5],  # Return first 5 IDs as preview.
    }


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Ask a question and get an answer with citations."""
    try:
        result = pipeline.query(
            question=request.question,
            collection_name=request.collection_name,
            top_k=request.top_k,
            top_k_reranked=request.top_k_reranked,
            use_reranker=request.use_reranker,
        )
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")

    return QueryResponse(
        answer=result.answer,
        citations=[
            CitationOut(
                text=c.text,
                source=c.source,
                page=c.page,
                score=round(c.score, 4),
            )
            for c in result.citations
        ],
        metadata=result.metadata,
    )


@app.post("/evaluate", response_model=EvalResponse)
async def evaluate_rag(request: EvalRequest) -> EvalResponse:
    """Run RAGAS-style evaluation on test queries."""
    eval_results: List[EvalResultOut] = []

    for tc in request.test_cases:
        # Run the pipeline to get answer + contexts.
        rag_result = pipeline.query(
            question=tc.question,
            collection_name=request.collection_name,
        )
        contexts = [c.text for c in rag_result.citations]

        score = evaluator.evaluate(
            question=tc.question,
            answer=rag_result.answer,
            contexts=contexts,
            ground_truth=tc.ground_truth,
        )

        eval_results.append(
            EvalResultOut(
                question=tc.question,
                faithfulness=round(score.faithfulness, 4),
                answer_relevancy=round(score.answer_relevancy, 4),
                context_precision=round(score.context_precision, 4),
                context_recall=round(score.context_recall, 4),
                overall=score.overall,
            )
        )

    avg = (
        sum(r.overall for r in eval_results) / len(eval_results)
        if eval_results
        else 0.0
    )

    return EvalResponse(results=eval_results, average_overall=round(avg, 4))
