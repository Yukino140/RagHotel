"""
FastAPI endpoints for the Hotel RAG system.
Provides REST API for document ingestion, querying, and system status.
"""

import os
import tempfile
import zipfile
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse

from app.core.models import *
from app.core.config import config
from app.rag import DocumentIngester, get_vector_store, get_retriever, get_llm_manager


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check if core components are working
        vector_store = get_vector_store()
        retriever = get_retriever()
        
        status = "ok"
        message = "All systems operational"
        
        # Basic functionality check
        try:
            vector_store.get_status()
            retriever.get_status()
        except Exception as e:
            status = "degraded"
            message = f"Some components have issues: {str(e)}"
        
        return HealthResponse(
            status=status,
            message=message,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        return HealthResponse(
            status="error",
            message=f"Health check failed: {str(e)}",
            timestamp=datetime.now().isoformat()
        )


@router.get("/models", response_model=ModelsResponse)
async def get_models():
    """Get information about loaded models."""
    try:
        # Get LLM info
        try:
            llm_manager = get_llm_manager()
            llm_info = llm_manager.get_model_info()
            llm_model_info = ModelInfo(
                name=llm_info["name"],
                type=llm_info["type"],
                device=llm_info["device"],
                quantized=llm_info["quantized"],
                status=llm_info["status"]
            )
        except Exception as e:
            llm_model_info = ModelInfo(
                name="unknown",
                type="unknown",
                device="unknown",
                quantized=False,
                status=f"error: {str(e)}"
            )
        
        # Get embedding info
        try:
            vector_store = get_vector_store()
            embedding_info = vector_store.embedding_manager.get_model_info()
            embedding_model_info = ModelInfo(
                name=embedding_info["name"],
                type="sentence-transformer",
                device=embedding_info["device"],
                quantized=False,
                status="loaded"
            )
        except Exception as e:
            embedding_model_info = ModelInfo(
                name="unknown",
                type="unknown",
                device="unknown",
                quantized=False,
                status=f"error: {str(e)}"
            )
        
        # Get vector store status
        try:
            vector_store = get_vector_store()
            vs_status = vector_store.get_status()
            vectorstore_status = f"loaded ({vs_status['document_count']} documents)"
        except Exception as e:
            vectorstore_status = f"error: {str(e)}"
        
        return ModelsResponse(
            llm=llm_model_info,
            embedding=embedding_model_info,
            vectorstore_status=vectorstore_status
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model information: {str(e)}")


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    files: Optional[List[UploadFile]] = File(None),
    directory: Optional[str] = None
):
    """
    Ingest documents into the vector store.
    Accepts either uploaded files or a directory path.
    """
    try:
        ingester = DocumentIngester()
        vector_store = get_vector_store()
        
        all_documents = []
        failed_files = []
        
        # Handle uploaded files
        if files:
            temp_dir = tempfile.mkdtemp()
            file_paths = []
            
            try:
                for file in files:
                    # Save uploaded file temporarily
                    file_path = os.path.join(temp_dir, file.filename)
                    with open(file_path, "wb") as buffer:
                        content = await file.read()
                        buffer.write(content)
                    
                    # Handle zip files
                    if file.filename.endswith('.zip'):
                        with zipfile.ZipFile(file_path, 'r') as zip_ref:
                            zip_ref.extractall(temp_dir)
                        # Add all extracted files
                        for root, dirs, filenames in os.walk(temp_dir):
                            for filename in filenames:
                                if not filename.endswith('.zip'):
                                    file_paths.append(os.path.join(root, filename))
                    else:
                        file_paths.append(file_path)
                
                # Ingest files
                documents, file_failures = ingester.ingest_files(file_paths)
                all_documents.extend(documents)
                failed_files.extend(file_failures)
                
            finally:
                # Clean up temporary files
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
        
        # Handle directory ingestion
        if directory:
            if not os.path.exists(directory):
                raise HTTPException(status_code=400, detail=f"Directory does not exist: {directory}")
            
            documents, dir_failures = ingester.ingest_directory(directory)
            all_documents.extend(documents)
            failed_files.extend(dir_failures)
        
        # Check if we have any documents to ingest
        if not all_documents and not failed_files:
            raise HTTPException(status_code=400, detail="No files provided for ingestion")
        
        # Add documents to vector store
        ingested_count = 0
        if all_documents:
            try:
                doc_ids = vector_store.add_documents(all_documents)
                ingested_count = len(doc_ids)
            except Exception as e:
                failed_files.append(f"Vector store error: {str(e)}")
        
        return IngestResponse(
            success=ingested_count > 0,
            message=f"Successfully ingested {ingested_count} document chunks" + 
                   (f". {len(failed_files)} files failed." if failed_files else ""),
            ingested_chunks_count=ingested_count,
            failed_files=failed_files
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during ingestion: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_hotels(request: QueryRequest):
    """
    Query for hotel recommendations using RAG.
    """
    try:
        # Validate inputs
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Get components
        retriever = get_retriever()
        llm_manager = get_llm_manager()
        
        # Retrieve relevant documents
        retrieved_docs = retriever.retrieve(
            query=request.query,
            k=request.top_k or config.retrieval.default_top_k
        )
        
        if not retrieved_docs:
            return QueryResponse(
                answer="I couldn't find any relevant hotel information for your query. Please try a different search or ensure documents have been ingested.",
                recommendations=[],
                raw_retriever_hits=[],
                model=llm_manager.get_model_info(),
                metadata={"query": request.query, "retrieved_count": 0}
            )
        
        # Generate response
        answer = llm_manager.generate_response(
            query=request.query,
            retrieved_docs=retrieved_docs,
            temperature=request.temperature or config.retrieval.default_temperature
        )
        
        # Format recommendations
        recommendations = []
        raw_hits = []
        
        for i, (doc, score, debug_info) in enumerate(retrieved_docs):
            # Extract highlights from metadata
            highlights = []
            
            # Add amenities as highlights
            if doc.metadata.get('amenities'):
                highlights.extend(doc.metadata['amenities'][:3])
            
            # Add features as highlights
            if doc.metadata.get('features'):
                highlights.extend(doc.metadata['features'][:3])
            
            # Add specific highlights based on content
            content_lower = doc.page_content.lower()
            if any(term in content_lower for term in ['beach', 'sea', 'ocean']):
                highlights.append("beach/sea view")
            if any(term in content_lower for term in ['spa', 'wellness']):
                highlights.append("spa/wellness")
            
            # Remove duplicates and limit
            highlights = list(set(highlights))[:5]
            
            # Create source chunks
            source_chunks = [SourceChunk(
                doc_id=doc.metadata.get('doc_id', f'doc_{i}'),
                text_snippet=doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                page=doc.metadata.get('page'),
                metadata=doc.metadata
            )]
            
            # Create recommendation
            recommendation = HotelRecommendation(
                hotel_id=doc.metadata.get('doc_id', f'hotel_{i}'),
                hotel_name=doc.metadata.get('hotel_name', f'Hotel {i+1}'),
                score=float(score),
                highlights=highlights,
                source_chunks=source_chunks
            )
            recommendations.append(recommendation)
            
            # Add raw hit info
            raw_hits.append({
                "document_id": doc.metadata.get('doc_id', f'doc_{i}'),
                "score": float(score),
                "hotel_name": doc.metadata.get('hotel_name', 'Unknown'),
                "metadata": doc.metadata,
                "debug_info": debug_info
            })
        
        return QueryResponse(
            answer=answer,
            recommendations=recommendations,
            raw_retriever_hits=raw_hits,
            model=llm_manager.get_model_info(),
            metadata={
                "query": request.query,
                "retrieved_count": len(retrieved_docs),
                "temperature": request.temperature or config.retrieval.default_temperature,
                "top_k": request.top_k or config.retrieval.default_top_k
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_raw(request: RetrieveRequest):
    """
    Raw retrieval endpoint for debugging purposes.
    Returns unprocessed retrieval results.
    """
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        retriever = get_retriever()
        
        # Get raw retrieval results
        raw_results = retriever.raw_retrieve(
            query=request.query,
            k=request.top_k or config.retrieval.default_top_k
        )
        
        return RetrieveResponse(
            query=request.query,
            results=raw_results,
            total_results=len(raw_results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during retrieval: {str(e)}")


# Additional utility endpoints

@router.get("/status")
async def get_system_status():
    """Get comprehensive system status."""
    try:
        vector_store = get_vector_store()
        retriever = get_retriever()
        
        status = {
            "vector_store": vector_store.get_status(),
            "retriever": retriever.get_status(),
            "config": {
                "chunk_size": config.document.chunk_size,
                "chunk_overlap": config.document.chunk_overlap,
                "default_top_k": config.retrieval.default_top_k,
                "default_temperature": config.retrieval.default_temperature
            }
        }
        
        return JSONResponse(content=status)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting system status: {str(e)}")


@router.delete("/clear")
async def clear_vector_store():
    """Clear all documents from the vector store."""
    try:
        vector_store = get_vector_store()
        vector_store.clear()
        
        return JSONResponse(content={
            "success": True,
            "message": "Vector store cleared successfully"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing vector store: {str(e)}")