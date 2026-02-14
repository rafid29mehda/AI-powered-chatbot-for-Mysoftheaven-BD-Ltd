from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import CORS_ORIGINS, HOST, PORT
from rag_pipeline import RAGPipeline

rag_pipeline = RAGPipeline()

# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup/shutdown lifecycle manager.

    """
    print("[APP] Starting Mysoft Heaven Chatbot...")
    rag_pipeline.initialize()
    print("[APP] RAG Pipeline initialized successfully. Server is ready.")
    yield
    print("[APP] Shutting down.")

# FastAPI App
app = FastAPI(
    title="Mysoft Heaven Chatbot API",
    description="RAG-powered AI chatbot for Mysoft Heaven (BD) Ltd.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Models (Request/Response Validation)
class ChatRequest(BaseModel):
    """Incoming chat message from the frontend."""
    message: str = Field(..., min_length=1, max_length=1000, description="User's question")
    session_id: str = Field(..., min_length=1, max_length=100, description="Browser session UUID")


class SourceInfo(BaseModel):
    """Metadata about a retrieved knowledge base chunk."""
    section: str
    score: float


class ChatResponse(BaseModel):
    """Response sent back to the frontend."""
    response: str
    sources: List[SourceInfo]
    confidence: float
    is_fallback: bool


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    index_loaded: bool
    total_sessions: int

# API Endpoints
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a chat message and return a RAG-generated response.

    """
    try:
        result = await rag_pipeline.get_response(
            question=request.message,
            session_id=request.session_id,
        )
        return ChatResponse(**result)
    except Exception as e:
        print(f"[APP] Chat error: {e}")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred. Please try again.",
        )


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    """
    return HealthResponse(
        status="healthy",
        index_loaded=rag_pipeline.vector_store_manager.vector_store is not None,
        total_sessions=len(rag_pipeline.sessions),
    )


@app.get("/api/suggested-questions")
async def suggested_questions():
    """
    Return starter questions for the chat UI.

    """
    return {
        "questions": [
            "What services does Mysoft Heaven offer?",
            "Tell me about your national projects",
            "What is the Land Development Tax System?",
            "What technologies do you use?",
            "How can I contact Mysoft Heaven?",
            "What government clients do you work with?",
            "What are your certifications and awards?",
            "Tell me about your banking solutions",
        ]
    }


@app.post("/api/clear-session")
async def clear_session(session_id: str):
    """Clear conversation history for a specific session."""
    cleared = rag_pipeline.clear_session(session_id)
    return {"cleared": cleared}


# Frontend Static Files
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
async def serve_index():
    """Serve the main chat interface."""
    return FileResponse(str(FRONTEND_DIR / "index.html"))


# Mount static files (CSS, JS) at /static
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


if __name__ == "__main__":
    uvicorn.run("app:app", host=HOST, port=PORT, reload=True)
