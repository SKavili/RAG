"""
FastAPI application for RBI compliance RAG system.
Provides chat endpoint and health check.
"""

from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from app.config import settings, get_pinecone_config
from app.logging_setup import get_logger
from app.rag_chain import get_rag_system

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RBI Compliance RAG API",
    description="RAG system for RBI compliance circulars",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    question: str = Field(..., description="Question about RBI compliance", min_length=1, max_length=1000)


class Source(BaseModel):
    """Source model for citations."""
    file_name: str = Field(..., description="Name of the source file")
    title: str = Field(..., description="Title of the document")
    page: str = Field(..., description="Page number")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    score: float = Field(..., description="Relevance score")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    answer: str = Field(..., description="Answer to the question")
    sources: List[Source] = Field(..., description="List of sources used")


class HealthResponse(BaseModel):
    """Response model for health check."""
    ok: bool = Field(..., description="Health status")
    index: str = Field(..., description="Pinecone index name")


# Global RAG system instance
rag_system = None


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup."""
    global rag_system
    try:
        logger.info("Starting RBI Compliance RAG API...")
        rag_system = get_rag_system()
        logger.info("RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status and index information
    """
    try:
        pinecone_config = get_pinecone_config()
        return HealthResponse(
            ok=True,
            index=pinecone_config["index_name"]
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint for RBI compliance questions.
    
    Args:
        request: Chat request with question
        
    Returns:
        Answer and sources
    """
    global rag_system
    
    if rag_system is None:
        raise HTTPException(status_code=500, detail="RAG system not initialized")
    
    try:
        logger.info(f"Received question: {request.question[:100]}...")
        
        # Query the RAG system
        answer, sources = rag_system.query(request.question)
        
        # Convert sources to Pydantic models
        source_models = [
            Source(
                file_name=source["file_name"],
                title=source["title"],
                page=source["page"],
                chunk_id=source["chunk_id"],
                score=source["score"]
            )
            for source in sources
        ]
        
        response = ChatResponse(
            answer=answer,
            sources=source_models
        )
        
        logger.info(f"Generated response with {len(sources)} sources")
        return response
        
    except Exception as e:
        logger.error(f"Error processing chat request: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "RBI Compliance RAG API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "chat": "/chat",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.log_level.lower()
    )
