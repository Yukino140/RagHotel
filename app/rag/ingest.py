"""
Document ingestion pipeline using LangChain.
Handles loading, chunking, and metadata extraction for hotel documents.
"""

import os
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.config import config


class HotelMetadataExtractor:
    """Extracts hotel-specific metadata from document content."""
    
    def __init__(self):
        # Patterns for extracting hotel metadata
        self.patterns = {
            'hotel_name': [
                r'(?:hotel|resort|inn|lodge|villa)[\s\w]*?(?=\n|\.|,|$)',
                r'^([A-Z][a-zA-Z\s&]+(?:Hotel|Resort|Inn|Lodge|Villa))',
                r'# ([A-Z][a-zA-Z\s&]+)'
            ],
            'location': [
                r'(?:location|address|situated)[:]\s*([^.\n]+)',
                r'(?:located|found)\s+(?:in|at|on)\s+([^.\n]+)'
            ],
            'price_category': [
                r'(?:price|budget|cost)[:]\s*(budget|economy|mid-range|medium|luxury|premium|high-end)',
                r'\$+\s*(?:budget|economy|mid-range|medium|luxury|premium|high-end)'
            ],
            'amenities': [
                r'(?:amenities|features|facilities)[:]\s*([^.\n]+)',
                r'(?:includes?|offers?)[:]\s*([^.\n]+)'
            ],
            'beach_distance': [
                r'(?:beach|ocean|sea)[\s\w]*?(?:distance|away|proximity)[:]\s*([^.\n]+)',
                r'(\d+)\s*(?:meters?|m|feet|ft|minutes?|min)\s+(?:from|to|away from)\s+(?:beach|ocean|sea)'
            ],
            'food_type': [
                r'(?:cuisine|food|restaurant|dining)[:]\s*([^.\n]+)',
                r'(?:serves?|specializes? in|offers?)[\s\w]*?(?:cuisine|food)[:]\s*([^.\n]+)'
            ],
            'family_friendly': [
                r'(family[\s-]?friendly|kids?\s+welcome|children\s+welcome)',
                r'(adults?\s+only|no\s+children)',
            ],
            'rating': [
                r'(?:rating|stars?)[:]\s*(\d+(?:\.\d+)?)',
                r'(\d+(?:\.\d+)?)\s*(?:stars?|\/5|out of 5)'
            ]
        }
    
    def extract_metadata(self, content: str, filename: str = "") -> Dict[str, Any]:
        """Extract metadata from document content."""
        metadata = {
            'source': filename,
            'hotel_name': '',
            'location': '',
            'price_category': '',
            'amenities': [],
            'beach_distance': '',
            'food_type': '',
            'family_friendly': None,
            'rating': None,
            'features': []
        }
        
        # Clean content for better extraction
        clean_content = re.sub(r'\s+', ' ', content.lower())
        
        # Extract hotel name (prefer title case version from original content)
        for pattern in self.patterns['hotel_name']:
            matches = re.findall(pattern, content, re.IGNORECASE | re.MULTILINE)
            if matches:
                metadata['hotel_name'] = matches[0].strip()
                break
        
        # If no hotel name found, use filename as fallback
        if not metadata['hotel_name'] and filename:
            metadata['hotel_name'] = Path(filename).stem.replace('_', ' ').title()
        
        # Extract other metadata
        for key, patterns in self.patterns.items():
            if key == 'hotel_name':  # Already processed
                continue
                
            for pattern in patterns:
                matches = re.findall(pattern, clean_content, re.IGNORECASE)
                if matches:
                    if key == 'family_friendly':
                        metadata[key] = 'adults only' not in matches[0].lower()
                    elif key == 'rating':
                        try:
                            metadata[key] = float(matches[0])
                        except:
                            metadata[key] = None
                    elif key == 'amenities':
                        # Split amenities by common delimiters
                        amenities_text = matches[0]
                        amenities = re.split(r'[,;·•\n]', amenities_text)
                        metadata[key] = [a.strip() for a in amenities if a.strip()]
                    else:
                        metadata[key] = matches[0].strip()
                    break
        
        # Extract features from content (pools, spa, wifi, etc.)
        feature_keywords = [
            'pool', 'spa', 'gym', 'fitness', 'wifi', 'parking', 'restaurant',
            'bar', 'beach access', 'sea view', 'ocean view', 'balcony',
            'terrace', 'garden', 'pet friendly', 'business center', 'conference'
        ]
        
        for feature in feature_keywords:
            if feature in clean_content:
                metadata['features'].append(feature)
        
        return metadata


class DocumentIngester:
    """Main document ingestion class."""
    
    def __init__(self):
        self.metadata_extractor = HotelMetadataExtractor()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.document.chunk_size,
            chunk_overlap=config.document.chunk_overlap,
            length_function=len,
        )
        
        # Supported file extensions
        self.loaders = {
            '.pdf': PyPDFLoader,
            '.txt': TextLoader,
            '.md': UnstructuredMarkdownLoader,
            '.docx': UnstructuredWordDocumentLoader,
            '.doc': UnstructuredWordDocumentLoader
        }
    
    def load_document(self, file_path: str) -> List[Document]:
        """Load a single document file."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension not in self.loaders:
            raise ValueError(f"Unsupported file type: {extension}")
        
        loader_class = self.loaders[extension]
        
        try:
            if extension == '.txt':
                loader = loader_class(str(file_path), encoding='utf-8')
            else:
                loader = loader_class(str(file_path))
            
            documents = loader.load()
            return documents
        
        except Exception as e:
            raise Exception(f"Error loading {file_path}: {str(e)}")
    
    def process_documents(self, documents: List[Document], source_file: str = "") -> List[Document]:
        """Process documents by extracting metadata and chunking."""
        processed_docs = []
        
        for doc in documents:
            # Extract metadata from document content
            extracted_metadata = self.metadata_extractor.extract_metadata(
                doc.page_content, source_file
            )
            
            # Merge with existing metadata
            doc.metadata.update(extracted_metadata)
            
            # Split document into chunks
            chunks = self.text_splitter.split_documents([doc])
            
            # Update each chunk with the extracted metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata.update(extracted_metadata)
                chunk.metadata['chunk_id'] = f"{source_file}_chunk_{i}"
                processed_docs.append(chunk)
        
        return processed_docs
    
    def ingest_files(self, file_paths: List[str]) -> tuple[List[Document], List[str]]:
        """Ingest multiple files and return processed documents and failed files."""
        all_documents = []
        failed_files = []
        
        for file_path in file_paths:
            try:
                # Load document
                docs = self.load_document(file_path)
                
                # Process documents
                processed_docs = self.process_documents(docs, file_path)
                all_documents.extend(processed_docs)
                
            except Exception as e:
                failed_files.append(f"{file_path}: {str(e)}")
                continue
        
        return all_documents, failed_files
    
    def ingest_directory(self, directory_path: str, recursive: bool = True) -> tuple[List[Document], List[str]]:
        """Ingest all supported files from a directory."""
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Directory does not exist: {directory_path}")
        
        file_paths = []
        
        # Find all supported files
        for extension in self.loaders.keys():
            if recursive:
                pattern = f"**/*{extension}"
            else:
                pattern = f"*{extension}"
            
            file_paths.extend(directory.glob(pattern))
        
        # Convert to strings and limit number of files
        file_paths = [str(p) for p in file_paths[:config.document.max_docs_per_ingest]]
        
        return self.ingest_files(file_paths)