"""
Main FastAPI application for the Hotel RAG system.
"""

import os
import sys
from pathlib import Path

# Add the app directory to Python path for imports
app_dir = Path(__file__).parent
sys.path.insert(0, str(app_dir.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from app.api import router
from app.core.config import config


# Create FastAPI app
app = FastAPI(
    title="Hotel RAG API",
    description="""
    A Retrieval-Augmented Generation (RAG) system for hotel recommendations.
    
    ## Features
    - Document ingestion (PDF, TXT, DOCX, MD)
    - Semantic search using vector embeddings
    - AI-powered hotel recommendations
    - Metadata-based filtering and boosting
    
    ## Usage
    1. Ingest hotel documents using `/api/ingest`
    2. Query for recommendations using `/api/query`
    3. Debug retrieval with `/api/retrieve`
    4. Check system health with `/api/health`
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for Flutter/web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api", tags=["Hotel RAG"])


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Hotel RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
        "models": "/api/models"
    }


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    print("🏨 Hotel RAG API Starting...")
    print(f"📖 API Documentation: http://localhost:{config.api.port}/docs")
    print(f"🔍 Health Check: http://localhost:{config.api.port}/api/health")
    
    # Initialize core components (lazy loading will happen on first use)
    try:
        from app.rag import get_embedding_manager, get_vector_store
        
        # This will initialize the embedding manager
        embedding_manager = get_embedding_manager()
        print(f"✅ Embedding model loaded: {embedding_manager.model_name}")
        
        # This will initialize the vector store
        vector_store = get_vector_store()
        doc_count = vector_store.get_document_count()
        print(f"✅ Vector store ready: {doc_count} documents loaded")
        
    except Exception as e:
        print(f"⚠️  Warning during startup: {e}")
        print("   Components will be initialized on first use")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on application shutdown."""
    print("🔄 Hotel RAG API Shutting down...")


@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Custom 404 handler."""
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": "The requested endpoint does not exist",
            "available_endpoints": {
                "docs": "/docs",
                "health": "/api/health",
                "models": "/api/models",
                "ingest": "/api/ingest",
                "query": "/api/query",
                "retrieve": "/api/retrieve"
            }
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Custom 500 handler."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
            "help": "Check the server logs for more details"
        }
    )


def main():
    """Main entry point for running the server."""
    uvicorn.run(
        "app.main:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.reload,
        log_level=config.logging.level.lower()
    )


if __name__ == "__main__":
    main()