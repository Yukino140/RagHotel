"""
Configuration management for the Hotel RAG system.
Handles environment variables and application settings.
"""

import os
from typing import Optional, Literal
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get absolute path to the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ModelConfig(BaseSettings):
    """Configuration for the language model."""
    
    name: str = Field(default="microsoft/DialoGPT-small")
    type: Literal["huggingface", "ggml", "endpoint"] = Field(default="huggingface")
    path: str = Field(default="./models/")
    device: str = Field(default="auto")
    use_quantization: bool = Field(default=True)
    quantization_bits: int = Field(default=4)

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'name': os.getenv('RAG_MODEL_NAME', 'microsoft/DialoGPT-small'),
            'type': os.getenv('RAG_MODEL_TYPE', 'huggingface'),
            'path': os.getenv('RAG_MODEL_PATH', './models/'),
            'device': os.getenv('RAG_MODEL_DEVICE', 'auto'),
            'use_quantization': os.getenv('RAG_USE_QUANTIZATION', 'true').lower() == 'true',
            'quantization_bits': int(os.getenv('RAG_QUANTIZATION_BITS', '4'))
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class VectorStoreConfig(BaseSettings):
    """Configuration for the vector store and embeddings."""
    
    type: Literal["faiss", "chroma"] = Field(default="faiss")
    path: str = Field(default="./data/vectorstore")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    embedding_device: str = Field(default="cpu")

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'type': os.getenv('RAG_VECTOR_STORE_TYPE', 'faiss'),
            'path': os.getenv('RAG_VECTOR_STORE_PATH', './data/vectorstore'),
            'embedding_model': os.getenv('RAG_EMBEDDING_MODEL', 'all-MiniLM-L6-v2'),
            'embedding_device': os.getenv('RAG_EMBEDDING_DEVICE', 'cpu')
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class DocumentConfig(BaseSettings):
    """Configuration for document processing."""
    
    chunk_size: int = Field(default=400)
    chunk_overlap: int = Field(default=50)
    max_docs_per_ingest: int = Field(default=100)

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'chunk_size': int(os.getenv('RAG_CHUNK_SIZE', '400')),
            'chunk_overlap': int(os.getenv('RAG_CHUNK_OVERLAP', '50')),
            'max_docs_per_ingest': int(os.getenv('RAG_MAX_DOCS_PER_INGEST', '100'))
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class RetrievalConfig(BaseSettings):
    """Configuration for retrieval and generation."""
    
    default_top_k: int = Field(default=5)
    default_temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=512)

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'default_top_k': int(os.getenv('RAG_DEFAULT_TOP_K', '5')),
            'default_temperature': float(os.getenv('RAG_DEFAULT_TEMPERATURE', '0.0')),
            'max_tokens': int(os.getenv('RAG_MAX_TOKENS', '512'))
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class APIConfig(BaseSettings):
    """Configuration for the API server."""
    
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    reload: bool = Field(default=True)

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'host': os.getenv('RAG_API_HOST', '0.0.0.0'),
            'port': int(os.getenv('RAG_API_PORT', '8000')),
            'reload': os.getenv('RAG_API_RELOAD', 'true').lower() == 'true'
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class StreamlitConfig(BaseSettings):
    """Configuration for the Streamlit UI."""
    
    host: str = Field(default="localhost")
    port: int = Field(default=8501)

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'host': os.getenv('RAG_STREAMLIT_HOST', 'localhost'),
            'port': int(os.getenv('RAG_STREAMLIT_PORT', '8501'))
        }
        env_values.update(kwargs)
        super().__init__(**env_values)


class LoggingConfig(BaseSettings):
    """Configuration for logging."""
    
    level: str = Field(default="INFO")

    def __init__(self, **kwargs):
        # Manually load environment variables with specific names
        env_values = {
            'level': os.getenv('RAG_LOG_LEVEL', 'INFO')
        }
        env_values.update(kwargs)
        super().__init__(**env_values)
    
    class Config:
        env_prefix = ""
        env_file = ".env"
        extra = "ignore"


class Config:
    """Main configuration class that aggregates all configs."""
    
    def __init__(self):
        self.model = ModelConfig()
        self.vectorstore = VectorStoreConfig()
        self.document = DocumentConfig()
        self.retrieval = RetrievalConfig()
        self.api = APIConfig()
        self.streamlit = StreamlitConfig()
        self.logging = LoggingConfig()
        
        # Ensure directories exist
        self._create_directories()
    
    def _create_directories(self):
        """Create necessary directories if they don't exist."""
        # Convert relative paths to absolute paths based on current working directory
        base_dir = os.getcwd()
        
        directories_to_create = [
            self.model.path,
            self.vectorstore.path,
        ]
        
        for directory in directories_to_create:
            if not directory or not directory.strip():
                continue
                
            try:
                # Handle relative paths
                if directory.startswith('./'):
                    directory = os.path.join(base_dir, directory[2:])
                elif not os.path.isabs(directory):
                    directory = os.path.join(base_dir, directory)
                
                # Normalize the path for Windows
                clean_directory = os.path.normpath(directory)
                
                # Validate it's a reasonable path
                if len(clean_directory) > 260:
                    print(f"Warning: Path too long, skipping: {clean_directory}")
                    continue
                    
                # Check if it looks like a system PATH variable (contains semicolons)
                if ';' in clean_directory and len(clean_directory) > 100:
                    print(f"Warning: Skipping invalid path (looks like PATH variable): {clean_directory[:100]}...")
                    continue
                
                # Create the directory
                if not os.path.exists(clean_directory):
                    os.makedirs(clean_directory, exist_ok=True)
                    print(f"Created directory: {clean_directory}")
                    
            except (OSError, TypeError, ValueError) as e:
                print(f"Warning: Could not create directory {directory}: {e}")
                continue


# Global config instance
config = Config()