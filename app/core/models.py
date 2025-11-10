"""
Pydantic models for API requests and responses.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    files: Optional[List[str]] = Field(default=None, description="List of file paths to ingest")
    directory: Optional[str] = Field(default=None, description="Directory path to ingest recursively")


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    success: bool
    message: str
    ingested_chunks_count: int
    failed_files: List[str] = []


class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    query: str = Field(..., description="User query about hotels")
    top_k: Optional[int] = Field(default=5, description="Number of documents to retrieve")
    temperature: Optional[float] = Field(default=0.0, description="LLM temperature for generation")


class SourceChunk(BaseModel):
    """Model for source document chunks."""
    doc_id: str
    text_snippet: str
    page: Optional[int] = None
    metadata: Dict[str, Any] = {}


class HotelRecommendation(BaseModel):
    """Model for hotel recommendations."""
    hotel_id: str
    hotel_name: str
    score: float
    highlights: List[str]
    source_chunks: List[SourceChunk]


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    answer: str
    recommendations: List[HotelRecommendation] = []
    raw_retriever_hits: List[Dict[str, Any]] = []
    model: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}


class RetrieveRequest(BaseModel):
    """Request model for raw retrieval (debugging)."""
    query: str
    top_k: Optional[int] = Field(default=5)


class RetrieveResponse(BaseModel):
    """Response model for raw retrieval."""
    query: str
    results: List[Dict[str, Any]]
    total_results: int


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    message: Optional[str] = None
    timestamp: str
    version: str = "1.0.0"


class ModelInfo(BaseModel):
    """Model information."""
    name: str
    type: str
    device: str
    quantized: bool
    status: str


class ModelsResponse(BaseModel):
    """Response model for model information."""
    llm: ModelInfo
    embedding: ModelInfo
    vectorstore_status: str