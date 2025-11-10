"""
Embeddings management for the RAG system.
Handles text embedding using sentence-transformers or model-specific embeddings.
"""

import os
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from app.core.config import config


class EmbeddingManager:
    """Manages text embeddings for the RAG system."""
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.model_name = model_name or config.vectorstore.embedding_model
        self.device = device or config.vectorstore.embedding_device
        self.model = None
        self.embedding_dim = None
        
        # Initialize embedding model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model."""
        try:
            # Load sentence transformer model
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            print(f"Loaded embedding model: {self.model_name}")
            print(f"Embedding dimension: {self.embedding_dim}")
            print(f"Device: {self.device}")
            
        except Exception as e:
            raise Exception(f"Failed to load embedding model {self.model_name}: {str(e)}")
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing
            
        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])
        
        try:
            # Encode texts in batches
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 50
            )
            
            return embeddings
            
        except Exception as e:
            raise Exception(f"Failed to embed texts: {str(e)}")
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        
        Args:
            query: Query string to embed
            
        Returns:
            numpy array embedding with shape (embedding_dim,)
        """
        try:
            embedding = self.model.encode(
                query,
                convert_to_numpy=True
            )
            return embedding
            
        except Exception as e:
            raise Exception(f"Failed to embed query: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.embedding_dim
    
    def get_model_info(self) -> dict:
        """Get model information."""
        return {
            "name": self.model_name,
            "dimension": self.embedding_dim,
            "device": self.device,
            "max_seq_length": getattr(self.model, 'max_seq_length', 'unknown')
        }


# Global embedding manager instance
embedding_manager = None


def get_embedding_manager() -> EmbeddingManager:
    """Get or create the global embedding manager instance."""
    global embedding_manager
    if embedding_manager is None:
        embedding_manager = EmbeddingManager()
    return embedding_manager