"""
Vector store management using FAISS.
Handles storage, indexing, and retrieval of document embeddings.
"""

import os
import pickle
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from pathlib import Path

import faiss
from langchain_core.documents import Document

from app.core.config import config
from app.rag.embeddings import get_embedding_manager


class FAISSVectorStore:
    """FAISS-based vector store for document embeddings."""
    
    def __init__(self, persist_directory: Optional[str] = None):
        self.persist_directory = persist_directory or config.vectorstore.path
        self.embedding_manager = get_embedding_manager()
        
        # FAISS index and metadata storage
        self.index = None
        self.documents = []  # Store original documents
        self.document_metadata = []  # Store document metadata
        self.is_loaded = False
        
        # Ensure persistence directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Try to load existing index
        self._load_index()
    
    def _get_index_path(self) -> str:
        """Get the path to the FAISS index file."""
        return os.path.join(self.persist_directory, "faiss_index.bin")
    
    def _get_metadata_path(self) -> str:
        """Get the path to the metadata file."""
        return os.path.join(self.persist_directory, "metadata.pkl")
    
    def _get_documents_path(self) -> str:
        """Get the path to the documents file."""
        return os.path.join(self.persist_directory, "documents.pkl")
    
    def _create_index(self, dimension: int) -> faiss.Index:
        """Create a new FAISS index."""
        # Use IndexFlatIP for inner product (cosine similarity after normalization)
        index = faiss.IndexFlatIP(dimension)
        return index
    
    def _load_index(self) -> bool:
        """Load existing FAISS index and metadata."""
        index_path = self._get_index_path()
        metadata_path = self._get_metadata_path()
        documents_path = self._get_documents_path()
        
        if not all(os.path.exists(p) for p in [index_path, metadata_path, documents_path]):
            return False
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load metadata
            with open(metadata_path, 'rb') as f:
                self.document_metadata = pickle.load(f)
            
            # Load documents
            with open(documents_path, 'rb') as f:
                self.documents = pickle.load(f)
            
            self.is_loaded = True
            print(f"Loaded existing vector store with {self.index.ntotal} documents")
            return True
            
        except Exception as e:
            print(f"Error loading existing vector store: {e}")
            return False
    
    def _save_index(self):
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            return
        
        try:
            # Save FAISS index
            faiss.write_index(self.index, self._get_index_path())
            
            # Save metadata
            with open(self._get_metadata_path(), 'wb') as f:
                pickle.dump(self.document_metadata, f)
            
            # Save documents
            with open(self._get_documents_path(), 'wb') as f:
                pickle.dump(self.documents, f)
            
            print(f"Saved vector store with {self.index.ntotal} documents")
            
        except Exception as e:
            raise Exception(f"Error saving vector store: {e}")
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        try:
            # Extract text content for embedding
            texts = [doc.page_content for doc in documents]
            
            # Generate embeddings
            embeddings = self.embedding_manager.embed_texts(texts)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Create index if it doesn't exist
            if self.index is None:
                embedding_dim = embeddings.shape[1]
                self.index = self._create_index(embedding_dim)
            
            # Add embeddings to index
            self.index.add(embeddings)
            
            # Store documents and metadata
            doc_ids = []
            for i, doc in enumerate(documents):
                doc_id = f"doc_{len(self.documents) + i}"
                doc_ids.append(doc_id)
                
                # Store document
                self.documents.append(doc)
                
                # Store metadata with doc_id
                metadata = doc.metadata.copy()
                metadata['doc_id'] = doc_id
                metadata['text_length'] = len(doc.page_content)
                self.document_metadata.append(metadata)
            
            # Persist to disk
            self._save_index()
            
            return doc_ids
            
        except Exception as e:
            raise Exception(f"Error adding documents to vector store: {e}")
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Perform similarity search.
        
        Args:
            query: Query string
            k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of tuples (Document, similarity_score)
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_manager.embed_query(query)
            query_embedding = query_embedding.reshape(1, -1)
            
            # Normalize query embedding
            faiss.normalize_L2(query_embedding)
            
            # Search
            scores, indices = self.index.search(query_embedding, min(k * 2, self.index.ntotal))
            
            # Filter results and apply metadata filters
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # No more results
                    break
                
                doc = self.documents[idx]
                metadata = self.document_metadata[idx]
                
                # Apply metadata filters if provided
                if filter_metadata:
                    if not self._matches_filter(metadata, filter_metadata):
                        continue
                
                results.append((doc, float(score)))
            
            # Return top k results
            return results[:k]
            
        except Exception as e:
            raise Exception(f"Error during similarity search: {e}")
    
    def _matches_filter(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches the provided filters."""
        for key, value in filters.items():
            if key not in metadata:
                return False
            
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            else:
                if metadata[key] != value:
                    return False
        
        return True
    
    def get_document_count(self) -> int:
        """Get the total number of documents in the store."""
        if self.index is None:
            return 0
        return self.index.ntotal
    
    def clear(self):
        """Clear all documents from the vector store."""
        self.index = None
        self.documents = []
        self.document_metadata = []
        
        # Remove persisted files
        for path in [self._get_index_path(), self._get_metadata_path(), self._get_documents_path()]:
            if os.path.exists(path):
                os.remove(path)
    
    def get_status(self) -> Dict[str, Any]:
        """Get vector store status information."""
        return {
            "type": "FAISS",
            "document_count": self.get_document_count(),
            "persist_directory": self.persist_directory,
            "is_loaded": self.is_loaded,
            "embedding_model": self.embedding_manager.get_model_info()
        }


# Global vector store instance
vector_store = None


def get_vector_store() -> FAISSVectorStore:
    """Get or create the global vector store instance."""
    global vector_store
    if vector_store is None:
        vector_store = FAISSVectorStore()
    return vector_store