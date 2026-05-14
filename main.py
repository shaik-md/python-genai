"""
main.py
───────
FastAPI backend for the RAG chatbot (Gemini Edition).
"""

import os
import tempfile
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_engine import RAGEngine

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# ─── Lifespan Manager ────────────────────────────────────────────────────────
# Modern replacement for @app.on_event("startup")
@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("🚀 Initializing RAG Engine with Groq...")
    # Ensure API Key exists
    if not os.getenv("GROQ_API_KEY"):
        logger.error("❌ GROQ_API_KEY not found in environment!")

    engine = RAGEngine()
    yield
    logger.info("🛑 Shutting down...")

app = FastAPI(
    title="RAG Chatbot API",
    description="PDF-powered chatbot using ChromaDB + Gemini 1.5",
    version="1.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: Optional[RAGEngine] = None

# ─── Request / Response Models ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    document_filter: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    usage: Optional[dict] = None

class UploadResponse(BaseModel):
    status: str
    document: str
    pages: int
    chunks: int
    message: str

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "engine_ready": engine is not None,
        "total_chunks": engine.collection.count() if engine else 0
    }

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # doc_id is passed as the filename
        result = engine.ingest_pdf(tmp_path, doc_id=file.filename)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail="Internal ingestion error")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if result["status"] == "already_exists":
        return UploadResponse(
            status="already_exists",
            document=file.filename,
            pages=0,
            chunks=result["chunks"],
            message=f"'{file.filename}' is already in the vector store."
        )

    return UploadResponse(
        status="success",
        document=result.get("document", file.filename),
        pages=result.get("pages", 0),
        chunks=result.get("chunks", 0),
        message="PDF ingested successfully."
    )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if engine.collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")

    # Fixed: mapping document_filter (API) to source_filter (Engine)
    result = engine.query(
        question=request.question
    )
    return ChatResponse(**result)

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    if engine.collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")

    def event_stream():
        try:
            # Fixed: passing source_filter to query_stream
            for chunk in engine.query_stream(
                question=request.question,
                source_filter=request.document_filter
            ):
                # Gemini returns text chunks; we escape for SSE compatibility
                yield f"data: {chunk}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/documents")
async def list_documents():
    docs = engine.list_documents()
    return {"documents": docs, "total": len(docs)}

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    result = engine.delete_document(doc_id)
    return {"message": f"Deleted {doc_id}", **result}

# ─── Main Execution ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)