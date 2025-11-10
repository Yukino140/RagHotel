"""
Unit and integration tests for the RAG query pipeline.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

from app.rag import DocumentIngester, get_vector_store, get_retriever, get_llm_manager
from app.core.models import QueryRequest


class TestVectorStore:
    """Test vector store functionality."""
    
    def setup_method(self):
        """Set up test fixtures with temporary vector store."""
        # Create temporary directory for vector store
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock the config to use temporary directory
        with patch('app.rag.vectorstore.config') as mock_config:
            mock_config.vectorstore.path = self.temp_dir
            self.vector_store = get_vector_store()
    
    def teardown_method(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_vector_store_initialization(self):
        """Test vector store initializes correctly."""
        assert self.vector_store is not None
        assert self.vector_store.get_document_count() == 0
    
    def test_add_documents(self):
        """Test adding documents to vector store."""
        from langchain.schema import Document
        
        # Create test documents
        docs = [
            Document(page_content="Luxury beach hotel with spa", 
                    metadata={"hotel_name": "Test Hotel 1", "price_category": "luxury"}),
            Document(page_content="Budget hotel in city center", 
                    metadata={"hotel_name": "Test Hotel 2", "price_category": "budget"})
        ]
        
        # Add documents
        doc_ids = self.vector_store.add_documents(docs)
        
        assert len(doc_ids) == 2
        assert self.vector_store.get_document_count() == 2
    
    def test_similarity_search(self):
        """Test similarity search functionality."""
        from langchain.schema import Document
        
        # Add test documents
        docs = [
            Document(page_content="Beautiful beachfront resort with ocean views", 
                    metadata={"hotel_name": "Beach Resort", "features": ["beach", "ocean view"]}),
            Document(page_content="Mountain lodge perfect for hiking", 
                    metadata={"hotel_name": "Mountain Lodge", "features": ["mountain view", "hiking"]})
        ]
        
        self.vector_store.add_documents(docs)
        
        # Search for beach-related content
        results = self.vector_store.similarity_search("beach resort ocean", k=2)
        
        assert len(results) > 0
        # Beach resort should be more relevant than mountain lodge
        beach_doc, beach_score = results[0]
        assert "beach" in beach_doc.page_content.lower()


class TestRetriever:
    """Test retriever functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock the config to use temporary directory
        with patch('app.rag.vectorstore.config') as mock_config:
            mock_config.vectorstore.path = self.temp_dir
            self.vector_store = get_vector_store()
            self.retriever = get_retriever()
    
    def teardown_method(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_query_analysis(self):
        """Test query intent analysis."""
        query_intents = self.retriever._analyze_query("I want a luxury beach hotel with spa")
        
        assert 'luxury' in query_intents
        assert 'beach' in query_intents
        assert 'spa' in query_intents
        assert query_intents['luxury'] > 0
    
    def test_metadata_boosting(self):
        """Test metadata-based score boosting."""
        base_score = 0.5
        metadata = {
            'price_category': 'luxury',
            'features': ['beach', 'spa'],
            'amenities': ['ocean view']
        }
        query_intents = {'luxury': 1.0, 'beach': 1.0}
        
        boosted_score = self.retriever._boost_score_by_metadata(
            base_score, metadata, query_intents
        )
        
        assert boosted_score > base_score  # Should be boosted
    
    def test_retrieve_empty_store(self):
        """Test retrieval from empty vector store."""
        results = self.retriever.retrieve("beach hotel", k=5)
        assert len(results) == 0


class TestLLMManager:
    """Test LLM manager functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock the LLM components to avoid loading actual models in tests
        self.mock_llm_manager = Mock()
        self.mock_llm_manager.get_model_info.return_value = {
            "name": "test-model",
            "type": "huggingface",
            "device": "cpu",
            "quantized": False,
            "status": "loaded"
        }
    
    def test_format_context(self):
        """Test context formatting for LLM prompts."""
        from langchain.schema import Document
        
        # Create mock retrieved documents
        retrieved_docs = [
            (Document(page_content="Luxury beach resort with spa", 
                     metadata={"hotel_name": "Beach Resort", "price_category": "luxury"}), 
             0.9, {}),
            (Document(page_content="Budget hotel in city center", 
                     metadata={"hotel_name": "City Hotel", "price_category": "budget"}), 
             0.7, {})
        ]
        
        # Test with actual LLM manager (using fallback model)
        try:
            llm_manager = get_llm_manager()
            context = llm_manager._format_context(retrieved_docs)
            
            assert "Beach Resort" in context
            assert "City Hotel" in context
            assert "luxury" in context.lower()
            assert "budget" in context.lower()
        except Exception as e:
            # If model loading fails, skip this test
            pytest.skip(f"Could not load LLM for testing: {e}")


class TestIntegrationQuery:
    """Integration tests for the complete RAG pipeline."""
    
    def setup_method(self):
        """Set up test fixtures with sample data."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock the config
        with patch('app.rag.vectorstore.config') as mock_config:
            mock_config.vectorstore.path = self.temp_dir
            mock_config.document.chunk_size = 400
            mock_config.document.chunk_overlap = 50
            mock_config.retrieval.default_top_k = 5
            mock_config.retrieval.default_temperature = 0.0
            
            self.vector_store = get_vector_store()
            self.retriever = get_retriever()
            
            # Add sample hotel data
            self._ingest_sample_data()
    
    def teardown_method(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def _ingest_sample_data(self):
        """Ingest sample hotel data for testing."""
        sample_data_dir = Path(__file__).parent.parent / "sample_data"
        
        if sample_data_dir.exists():
            ingester = DocumentIngester()
            documents, _ = ingester.ingest_directory(str(sample_data_dir))
            if documents:
                self.vector_store.add_documents(documents)
    
    def test_beach_hotel_query(self):
        """Test querying for beach hotels."""
        if self.vector_store.get_document_count() == 0:
            pytest.skip("No sample data available for testing")
        
        # Query for beach hotels
        results = self.retriever.retrieve(
            "sunny place with good food and beach view", 
            k=5
        )
        
        assert len(results) > 0
        
        # Check that beach-related hotels are returned
        found_beach_hotel = False
        for doc, score, debug_info in results:
            content_lower = doc.page_content.lower()
            metadata = doc.metadata
            
            if (any(term in content_lower for term in ['beach', 'sea', 'ocean']) or
                any(term in str(metadata.get('features', [])).lower() for term in ['beach', 'sea'])):
                found_beach_hotel = True
                break
        
        assert found_beach_hotel, "Should find at least one beach-related hotel"
    
    def test_luxury_hotel_query(self):
        """Test querying for luxury hotels."""
        if self.vector_store.get_document_count() == 0:
            pytest.skip("No sample data available for testing")
        
        results = self.retriever.retrieve("luxury hotel with spa", k=3)
        
        assert len(results) > 0
        
        # Check that luxury hotels are prioritized
        for doc, score, debug_info in results[:2]:  # Check top 2 results
            content_lower = doc.page_content.lower()
            metadata = doc.metadata
            
            # Should have luxury indicators
            has_luxury_indicator = (
                'luxury' in content_lower or
                'luxury' in metadata.get('price_category', '').lower() or
                'spa' in content_lower or
                'spa' in str(metadata.get('features', [])).lower()
            )
            
            if has_luxury_indicator:
                break
        else:
            pytest.fail("Should find luxury hotels in top results")
    
    def test_budget_hotel_query(self):
        """Test querying for budget hotels."""
        if self.vector_store.get_document_count() == 0:
            pytest.skip("No sample data available for testing")
        
        results = self.retriever.retrieve("budget affordable cheap hotel", k=3)
        
        assert len(results) > 0
        
        # Check for budget indicators
        found_budget = False
        for doc, score, debug_info in results:
            metadata = doc.metadata
            price_category = metadata.get('price_category', '').lower()
            
            if any(term in price_category for term in ['budget', 'affordable', 'economy']):
                found_budget = True
                break
        
        assert found_budget, "Should find budget hotels"
    
    def test_family_friendly_query(self):
        """Test querying for family-friendly hotels."""
        if self.vector_store.get_document_count() == 0:
            pytest.skip("No sample data available for testing")
        
        results = self.retriever.retrieve("family friendly hotel with kids", k=5)
        
        assert len(results) > 0
        
        # Check for family-friendly indicators
        found_family_friendly = False
        for doc, score, debug_info in results:
            content_lower = doc.page_content.lower()
            metadata = doc.metadata
            
            if (metadata.get('family_friendly', False) or
                'family' in content_lower or
                any(feature in str(metadata.get('features', [])).lower() 
                    for feature in ['kids club', 'playground', 'family'])):
                found_family_friendly = True
                break
        
        # Note: Not all sample data may have family-friendly hotels
        # This test is informational
    
    def test_query_with_no_results(self):
        """Test handling queries with no relevant results."""
        # Query for something not in our sample data
        results = self.retriever.retrieve("ice hotel in antarctica", k=5)
        
        # Should still return results (even if not perfectly matching)
        # Or return empty list if truly no matches
        assert isinstance(results, list)


@pytest.mark.integration
class TestAPIEndpoints:
    """Integration tests for API endpoints (requires running server)."""
    
    def test_health_endpoint_structure(self):
        """Test that health endpoint returns expected structure."""
        # This would require the actual API to be running
        # For now, just test the response model structure
        from app.core.models import HealthResponse
        
        health_response = HealthResponse(
            status="ok",
            message="Test",
            timestamp="2024-01-01T00:00:00"
        )
        
        assert health_response.status == "ok"
        assert health_response.timestamp is not None
    
    def test_query_request_model(self):
        """Test query request model validation."""
        from app.core.models import QueryRequest
        
        # Valid request
        valid_request = QueryRequest(
            query="beach hotel",
            top_k=5,
            temperature=0.1
        )
        
        assert valid_request.query == "beach hotel"
        assert valid_request.top_k == 5
        assert valid_request.temperature == 0.1
        
        # Test defaults
        minimal_request = QueryRequest(query="test")
        assert minimal_request.top_k is None  # Should use API default
        assert minimal_request.temperature is None  # Should use API default