# Hotel RAG Project Structure

```
hotel-rag/
├── README.md                     # Main documentation
├── API_REFERENCE.md              # API documentation for Flutter
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment configuration template
├── .gitignore                    # Git ignore rules
├── start_server.bat              # Windows startup script
├── start_server.sh               # Linux/macOS startup script
├── validate_setup.py             # System validation script
│
├── app/                          # FastAPI application
│   ├── __init__.py
│   ├── main.py                   # FastAPI app entry point
│   ├── api/                      # API endpoints
│   │   ├── __init__.py
│   │   └── endpoints.py          # REST API routes
│   ├── core/                     # Core configuration
│   │   ├── __init__.py
│   │   ├── config.py             # Configuration management
│   │   └── models.py             # Pydantic models
│   └── rag/                      # RAG system components
│       ├── __init__.py
│       ├── ingest.py             # Document ingestion pipeline
│       ├── embeddings.py         # Text embeddings manager
│       ├── vectorstore.py        # FAISS vector store
│       ├── retriever.py          # Document retrieval with boosting
│       └── llm.py                # 4B LLM integration
│
├── streamlit_app/               # Testing UI
│   └── app.py                   # Streamlit interface
│
├── tests/                       # Test suite
│   ├── __init__.py
│   ├── conftest.py             # Test configuration
│   ├── test_ingest.py          # Ingestion tests
│   └── test_query.py           # Query pipeline tests
│
└── sample_data/                # Sample hotel documents
    ├── hotel_01_sunny_bay_resort.md
    ├── hotel_02_family_fun_beach.md
    ├── hotel_03_budget_beachside_inn.md
    ├── hotel_04_grand_business.md
    ├── hotel_05_wellness_spa_retreat.md
    ├── hotel_06_seaside_bistro.md
    ├── hotel_07_adventure_mountain_lodge.md
    ├── hotel_08_pet_paradise.md
    ├── hotel_09_eco_green_lodge.md
    ├── hotel_10_luxury_desert_oasis.md
    ├── hotel_11_city_center_budget.md
    └── hotel_12_romantic_villa_retreat.md
```

## Key Features

### ✅ Complete RAG Pipeline
- Document ingestion (PDF, TXT, DOCX, MD)
- Semantic embeddings with sentence-transformers
- FAISS vector store with persistence
- Metadata-based retrieval boosting
- 4B-parameter LLM integration with quantization

### ✅ Production-Ready API
- FastAPI with comprehensive OpenAPI docs
- Health checks and model status endpoints
- File upload and directory ingestion
- Structured JSON responses for Flutter
- Error handling and validation

### ✅ Interactive Testing
- Streamlit UI for end-to-end testing
- Document upload interface
- Chat interface with AI recommendations
- Raw API testing tools
- Visual result display

### ✅ Deployment Ready
- Windows batch script for easy startup
- Linux shell script with process management
- Virtual environment setup
- Dependency management
- Configuration templates

### ✅ Quality Assurance
- Comprehensive unit tests
- Integration tests with sample data
- System validation script
- Code structure following best practices
- Documentation for Flutter integration

## Quick Start

1. Run validation: `python validate_setup.py`
2. Start services: `start_server.bat` (Windows) or `./start_server.sh` (Linux)
3. Access API docs: http://localhost:8000/docs
4. Test UI: http://localhost:8501
5. Upload sample data and test queries

## Technical Stack

- **Backend**: FastAPI + Uvicorn
- **RAG Framework**: LangChain
- **Vector Store**: FAISS (local, persistent)
- **Embeddings**: Sentence-Transformers (all-MiniLM-L6-v2)
- **LLM**: 4B models with quantization support
- **UI**: Streamlit
- **Testing**: Pytest
- **Documentation**: OpenAPI/Swagger