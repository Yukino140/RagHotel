# Hotel RAG System 🏨

A production-ready Retrieval-Augmented Generation (RAG) system for hotel recommendations, built with FastAPI, LangChain, and optimized for speed and precision using 4B-parameter language models.

## Features ✨

- **📄 Document Ingestion**: Support for PDF, TXT, DOCX, and Markdown hotel documents
- **🔍 Semantic Search**: FAISS vector store with sentence-transformer embeddings
- **🤖 AI Recommendations**: 4B-parameter LLM integration with quantization support
- **🎯 Smart Retrieval**: Metadata-based boosting for hotel-specific queries
- **🚀 FastAPI Backend**: RESTful API with comprehensive documentation
- **🖥️ Streamlit UI**: Interactive testing interface for end-to-end validation
- **📱 Flutter-Ready**: JSON API designed for mobile app integration

## Quick Start 🚀

### Windows

```bash
# Clone or extract the project
cd hotel-rag

# Run the startup script (creates venv, installs deps, starts services)
start_server.bat
```

### Linux/macOS

```bash
# Make the script executable
chmod +x start_server.sh

# Run the startup script
./start_server.sh
```

The script will:
1. Create a Python virtual environment
2. Install all dependencies
3. Start FastAPI server on http://localhost:8000
4. Start Streamlit UI on http://localhost:8501

## Manual Setup 🔧

If you prefer manual setup:

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Copy the example environment file and customize:

```bash
cp .env.example .env
```

Edit `.env` to configure models and settings:

```env
# Model Configuration
MODEL_NAME=microsoft/DialoGPT-small
USE_QUANTIZATION=true
QUANTIZATION_BITS=4

# Vector Store
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=400
CHUNK_OVERLAP=50
```

### 3. Start Services

```bash
# Start FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# In another terminal, start Streamlit UI
streamlit run streamlit_app/app.py --server.port 8501
```

## Usage Guide 📖

### 1. Document Ingestion

Upload hotel documents via the API or Streamlit interface:

**API Method:**
```bash
curl -X POST "http://localhost:8000/api/ingest" \
  -F "files=@hotel1.md" \
  -F "files=@hotel2.pdf"
```

**Streamlit Method:**
1. Open http://localhost:8501
2. Go to "Document Ingestion" tab
3. Upload your hotel documents

### 2. Query Hotels

**API Method:**
```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "I want a sunny place with good food and a beach view, budget medium, family friendly",
    "top_k": 5,
    "temperature": 0.0
  }'
```

**Streamlit Method:**
1. Go to "Chat Interface" tab
2. Enter your query
3. View AI recommendations and sources

### 3. Sample Data

The project includes 12 sample hotel documents covering various attributes:

```bash
# Ingest sample data via API
curl -X POST "http://localhost:8000/api/ingest" \
  -F "directory=./sample_data"
```

Or use the Streamlit interface to upload the `sample_data` folder.

## API Documentation 📚

### Core Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/api/health` | GET | Health check |
| `/api/models` | GET | Model information |
| `/api/ingest` | POST | Upload documents |
| `/api/query` | POST | Get hotel recommendations |
| `/api/retrieve` | POST | Raw retrieval (debugging) |

### Full API Documentation

Visit http://localhost:8000/docs for interactive API documentation.

## Flutter Integration 📱

The API is designed for Flutter mobile app integration:

### Example Flutter HTTP Client

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;

class HotelRAGClient {
  static const String baseUrl = 'http://your-server:8000/api';
  
  static Future<Map<String, dynamic>> queryHotels({
    required String query,
    int topK = 5,
    double temperature = 0.0,
  }) async {
    final response = await http.post(
      Uri.parse('$baseUrl/query'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'query': query,
        'top_k': topK,
        'temperature': temperature,
      }),
    );
    
    if (response.statusCode == 200) {
      return jsonDecode(response.body);
    } else {
      throw Exception('Failed to query hotels: ${response.statusCode}');
    }
  }
  
  static Future<Map<String, dynamic>> checkHealth() async {
    final response = await http.get(Uri.parse('$baseUrl/health'));
    return jsonDecode(response.body);
  }
}
```

### Example Usage in Flutter

```dart
// Query for hotels
final result = await HotelRAGClient.queryHotels(
  query: 'luxury beachfront hotel with spa',
  topK: 3,
);

// Extract recommendations
final List recommendations = result['recommendations'];
for (final rec in recommendations) {
  print('Hotel: ${rec['hotel_name']}');
  print('Score: ${rec['score']}');
  print('Highlights: ${rec['highlights'].join(', ')}');
}
```

### JSON Response Format

```json
{
  "answer": "I recommend these hotels based on your criteria...",
  "recommendations": [
    {
      "hotel_id": "hotel_01",
      "hotel_name": "Sunny Bay Resort",
      "score": 0.92,
      "highlights": ["sea view", "on-site restaurant", "private beach"],
      "source_chunks": [
        {
          "doc_id": "hotel_01_chunk_1",
          "text_snippet": "Sunny Bay Resort offers pristine beaches...",
          "page": 1,
          "metadata": {
            "hotel_name": "Sunny Bay Resort",
            "price_category": "luxury",
            "location": "Maldives"
          }
        }
      ]
    }
  ],
  "model": {
    "name": "microsoft/DialoGPT-small",
    "temperature": 0.0
  },
  "metadata": {
    "query": "luxury hotel with spa",
    "retrieved_count": 5
  }
}
```

## Model Configuration 🔧

### Using Different 4B Models

The system is designed to work with various 4B-parameter models. To switch models, update your `.env` file:

```env
# Example configurations:

# Microsoft DialoGPT (default, fast)
MODEL_NAME=microsoft/DialoGPT-small

# GPT-2 variants
MODEL_NAME=gpt2-medium

# Llama-based models (if available)
MODEL_NAME=huggingface/llama-7b-4bit

# Custom model path
MODEL_NAME=/path/to/your/model
```

### Quantization Options

For CPU deployment or memory constraints:

```env
USE_QUANTIZATION=true
QUANTIZATION_BITS=4  # or 8
MODEL_DEVICE=cpu     # Force CPU usage
```

### GPU Configuration

For GPU acceleration:

```env
MODEL_DEVICE=auto    # Auto-detect best device
USE_QUANTIZATION=true
QUANTIZATION_BITS=4  # 4-bit quantization for GPU
```

## Testing 🧪

### Run Unit Tests

```bash
# Install test dependencies (included in requirements.txt)
pip install pytest pytest-asyncio

# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_ingest.py -v
python -m pytest tests/test_query.py -v

# Run integration tests (requires sample data)
python -m pytest tests/ -m integration -v
```

### Test with Sample Data

```bash
# The tests automatically use sample data from sample_data/
# Ensure sample data exists:
ls sample_data/

# Run integration test
python -m pytest tests/test_query.py::TestIntegrationQuery::test_beach_hotel_query -v
```

## Architecture 🏗️

### System Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FastAPI       │    │   Streamlit     │    │   Flutter       │
│   Backend       │    │   Test UI       │    │   Mobile App    │
└─────────┬───────┘    └─────────────────┘    └─────────────────┘
          │                       
          ▼                       
┌─────────────────┐
│   RAG Pipeline  │
├─────────────────┤
│ • Document      │
│   Ingestion     │
│ • Embeddings    │
│ • Vector Store  │
│ • Retrieval     │
│ • LLM Generation│
└─────────────────┘
```

### Data Flow

1. **Ingestion**: Documents → Chunking → Metadata Extraction → Embeddings → Vector Store
2. **Retrieval**: Query → Embedding → Similarity Search → Metadata Boosting → Ranking
3. **Generation**: Context + Query → LLM → Structured Response

### Design Decisions

- **4B Parameter Model**: Balance between quality and speed
- **FAISS Vector Store**: Fast similarity search with local persistence
- **Sentence Transformers**: Proven embeddings for semantic search
- **Metadata Boosting**: Hotel-specific enhancement of search relevance
- **Chunking Strategy**: 400 tokens with 50-token overlap for optimal context

## Deployment 🚀

### Production Deployment

For production deployment, consider:

1. **Environment Variables**: Use production-grade secrets management
2. **Model Hosting**: Deploy models on dedicated GPU instances
3. **Vector Store**: Consider cloud vector databases (Pinecone, Weaviate)
4. **API Gateway**: Add authentication and rate limiting
5. **Monitoring**: Implement logging and metrics collection

### Docker Deployment

```dockerfile
# Example Dockerfile structure
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment-Specific Configuration

```env
# Production
MODEL_DEVICE=cuda
LOG_LEVEL=WARNING
API_RELOAD=false

# Development
MODEL_DEVICE=cpu
LOG_LEVEL=DEBUG
API_RELOAD=true
```

## Troubleshooting 🔧

### Common Issues

**1. Model Loading Errors**
```bash
# Solution: Use smaller fallback model
MODEL_NAME=microsoft/DialoGPT-small
USE_QUANTIZATION=true
MODEL_DEVICE=cpu
```

**2. Memory Issues**
```bash
# Solution: Enable quantization and reduce chunk size
USE_QUANTIZATION=true
QUANTIZATION_BITS=4
CHUNK_SIZE=200
```

**3. Slow Performance**
```bash
# Solution: Optimize settings
EMBEDDING_DEVICE=cpu
DEFAULT_TOP_K=3
CHUNK_SIZE=300
```

**4. Import Errors**
```bash
# Solution: Verify Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
# or
python -m app.main
```

### Debug Mode

Enable detailed logging:

```env
LOG_LEVEL=DEBUG
```

### Health Checks

Monitor system health:

```bash
# Check API health
curl http://localhost:8000/api/health

# Check model status
curl http://localhost:8000/api/models

# Check system status
curl http://localhost:8000/api/status
```

## Contributing 🤝

### Development Setup

```bash
# Install development dependencies
pip install -e .
pip install pytest black flake8 mypy

# Run code formatting
black app/ tests/

# Run linting
flake8 app/ tests/

# Run type checking
mypy app/
```

### Testing Guidelines

- Write tests for new features
- Maintain >80% test coverage
- Test with sample data
- Include integration tests

## License 📄

This project is provided as-is for educational and development purposes. Please review and comply with the licenses of all dependencies, especially the language models and libraries used.

## Support 💬

For issues and questions:
1. Check the troubleshooting section
2. Review API documentation at http://localhost:8000/docs
3. Test with the Streamlit UI at http://localhost:8501
4. Check logs for detailed error messages

---

**Hotel RAG System** - Efficient, accurate hotel recommendations powered by AI 🏨✨