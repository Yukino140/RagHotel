"""
Unit tests for the document ingestion pipeline.
"""

import os
import pytest
import tempfile
from pathlib import Path
from app.rag.ingest import DocumentIngester, HotelMetadataExtractor


class TestHotelMetadataExtractor:
    """Test metadata extraction from hotel documents."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = HotelMetadataExtractor()
    
    def test_extract_hotel_name(self):
        """Test hotel name extraction."""
        content = "# Sunny Bay Resort\n\nA beautiful beachfront hotel..."
        metadata = self.extractor.extract_metadata(content)
        assert metadata['hotel_name'] == "Sunny Bay Resort"
    
    def test_extract_price_category(self):
        """Test price category extraction."""
        content = "Price: Luxury hotel with premium amenities"
        metadata = self.extractor.extract_metadata(content)
        assert "luxury" in metadata['price_category'].lower()
    
    def test_extract_amenities(self):
        """Test amenities extraction."""
        content = "Amenities: Pool, Spa, Restaurant, WiFi"
        metadata = self.extractor.extract_metadata(content)
        assert len(metadata['amenities']) > 0
        assert any('pool' in amenity.lower() for amenity in metadata['amenities'])
    
    def test_extract_features(self):
        """Test feature detection."""
        content = "The hotel features a beautiful pool and spa facilities."
        metadata = self.extractor.extract_metadata(content)
        assert 'pool' in metadata['features']
        assert 'spa' in metadata['features']
    
    def test_extract_rating(self):
        """Test rating extraction."""
        content = "Rating: 4.5/5 stars"
        metadata = self.extractor.extract_metadata(content)
        assert metadata['rating'] == 4.5


class TestDocumentIngester:
    """Test document ingestion functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.ingester = DocumentIngester()
    
    def create_temp_file(self, content: str, extension: str = ".md") -> str:
        """Create a temporary file with given content."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix=extension, delete=False)
        temp_file.write(content)
        temp_file.close()
        return temp_file.name
    
    def test_load_markdown_document(self):
        """Test loading markdown documents."""
        content = "# Test Hotel\n\nThis is a test hotel document."
        file_path = self.create_temp_file(content, ".md")
        
        try:
            documents = self.ingester.load_document(file_path)
            assert len(documents) > 0
            assert "test hotel" in documents[0].page_content.lower()
        finally:
            os.unlink(file_path)
    
    def test_load_text_document(self):
        """Test loading text documents."""
        content = "Test Hotel\n\nThis is a test hotel document."
        file_path = self.create_temp_file(content, ".txt")
        
        try:
            documents = self.ingester.load_document(file_path)
            assert len(documents) > 0
            assert "test hotel" in documents[0].page_content.lower()
        finally:
            os.unlink(file_path)
    
    def test_unsupported_file_type(self):
        """Test handling of unsupported file types."""
        file_path = self.create_temp_file("test", ".xyz")
        
        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                self.ingester.load_document(file_path)
        finally:
            os.unlink(file_path)
    
    def test_process_documents_chunks(self):
        """Test document processing and chunking."""
        from langchain.schema import Document
        
        # Create a long document that will be chunked
        long_content = "Hotel Description. " * 100
        doc = Document(page_content=long_content, metadata={"source": "test.md"})
        
        processed_docs = self.ingester.process_documents([doc], "test.md")
        
        # Should be split into multiple chunks
        assert len(processed_docs) > 1
        
        # Each chunk should have metadata
        for chunk in processed_docs:
            assert 'chunk_id' in chunk.metadata
            assert chunk.metadata['source'] == "test.md"
    
    def test_ingest_files_success(self):
        """Test successful file ingestion."""
        content = "# Beach Hotel\n\nAmenities: Pool, Beach access\nPrice: Mid-range"
        file_path = self.create_temp_file(content, ".md")
        
        try:
            documents, failed_files = self.ingester.ingest_files([file_path])
            assert len(documents) > 0
            assert len(failed_files) == 0
            assert documents[0].metadata['hotel_name'] == "Beach Hotel"
        finally:
            os.unlink(file_path)
    
    def test_ingest_files_with_failures(self):
        """Test ingestion with some failed files."""
        # Valid file
        valid_content = "# Valid Hotel\n\nThis is valid content."
        valid_file = self.create_temp_file(valid_content, ".md")
        
        # Invalid file path
        invalid_file = "/nonexistent/path/file.md"
        
        try:
            documents, failed_files = self.ingester.ingest_files([valid_file, invalid_file])
            assert len(documents) > 0  # Valid file should be processed
            assert len(failed_files) == 1  # Invalid file should fail
        finally:
            os.unlink(valid_file)


class TestIntegrationIngestion:
    """Integration tests for the complete ingestion pipeline."""
    
    def test_ingest_sample_data(self):
        """Test ingesting the sample hotel data."""
        sample_data_dir = Path(__file__).parent.parent / "sample_data"
        
        if not sample_data_dir.exists():
            pytest.skip("Sample data directory not found")
        
        ingester = DocumentIngester()
        documents, failed_files = ingester.ingest_directory(str(sample_data_dir))
        
        # Should successfully ingest multiple hotel documents
        assert len(documents) > 0
        assert len(failed_files) == 0
        
        # Check that different hotels are represented
        hotel_names = set()
        for doc in documents:
            hotel_name = doc.metadata.get('hotel_name', '')
            if hotel_name:
                hotel_names.add(hotel_name.lower())
        
        assert len(hotel_names) > 5  # Should have multiple different hotels
        
        # Check for expected hotel types
        expected_categories = ['luxury', 'budget', 'mid-range']
        found_categories = set()
        for doc in documents:
            price_cat = doc.metadata.get('price_category', '').lower()
            for cat in expected_categories:
                if cat in price_cat:
                    found_categories.add(cat)
        
        assert len(found_categories) >= 2  # Should have different price categories