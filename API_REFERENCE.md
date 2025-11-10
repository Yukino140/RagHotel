# Hotel RAG System - API Reference

## Quick Start

### Base URL
```
http://localhost:8000
```

### Authentication
Currently, no authentication is required for local development.

## Endpoints

### Health & Status

#### GET /api/health
Check system health status.

**Response:**
```json
{
  "status": "ok",
  "message": "All systems operational",
  "timestamp": "2024-01-01T12:00:00.000Z",
  "version": "1.0.0"
}
```

#### GET /api/models  
Get information about loaded models.

**Response:**
```json
{
  "llm": {
    "name": "microsoft/DialoGPT-small",
    "type": "huggingface",
    "device": "cpu",
    "quantized": true,
    "status": "loaded"
  },
  "embedding": {
    "name": "all-MiniLM-L6-v2",
    "type": "sentence-transformer", 
    "device": "cpu",
    "quantized": false,
    "status": "loaded"
  },
  "vectorstore_status": "loaded (45 documents)"
}
```

### Document Management

#### POST /api/ingest
Ingest hotel documents into the system.

**Request:**
- Form data with `files` (multiple file upload)
- Supported formats: PDF, TXT, DOCX, MD, ZIP

**Example:**
```bash
curl -X POST "http://localhost:8000/api/ingest" \
  -F "files=@hotel1.md" \
  -F "files=@hotel2.pdf"
```

**Response:**
```json
{
  "success": true,
  "message": "Successfully ingested 12 document chunks",
  "ingested_chunks_count": 12,
  "failed_files": []
}
```

### Query & Retrieval

#### POST /api/query
Get AI-powered hotel recommendations.

**Request:**
```json
{
  "query": "I want a sunny place with good food and a beach view, budget medium, family friendly",
  "top_k": 5,
  "temperature": 0.0
}
```

**Response:**
```json
{
  "answer": "Based on your requirements, I recommend these family-friendly hotels...",
  "recommendations": [
    {
      "hotel_id": "hotel_02",
      "hotel_name": "Family Fun Beach Hotel", 
      "score": 0.89,
      "highlights": ["family-friendly", "beach access", "pool"],
      "source_chunks": [
        {
          "doc_id": "hotel_02_chunk_1",
          "text_snippet": "Family Fun Beach Hotel is perfect for families...",
          "page": null,
          "metadata": {
            "hotel_name": "Family Fun Beach Hotel",
            "price_category": "mid-range",
            "family_friendly": true
          }
        }
      ]
    }
  ],
  "raw_retriever_hits": [...],
  "model": {
    "name": "microsoft/DialoGPT-small",
    "temperature": 0.0
  },
  "metadata": {
    "query": "I want a sunny place...",
    "retrieved_count": 5,
    "temperature": 0.0,
    "top_k": 5
  }
}
```

#### POST /api/retrieve
Raw document retrieval for debugging.

**Request:**
```json
{
  "query": "beach hotel",
  "top_k": 5
}
```

**Response:**
```json
{
  "query": "beach hotel",
  "results": [
    {
      "content": "Sunny Bay Resort is a luxury beachfront resort...",
      "score": 0.92,
      "metadata": {
        "hotel_name": "Sunny Bay Resort",
        "beach_distance": "Direct beach access"
      },
      "document_id": "hotel_01_chunk_1"
    }
  ],
  "total_results": 5
}
```

## Error Handling

All endpoints return appropriate HTTP status codes:

- `200` - Success
- `400` - Bad Request (invalid parameters)
- `404` - Not Found
- `500` - Internal Server Error

**Error Response Format:**
```json
{
  "detail": "Error description",
  "error": "Error type"
}
```

## Rate Limiting

Currently no rate limiting is implemented. For production use, consider implementing rate limiting based on your requirements.

## Flutter Integration Examples

### HTTP Client Setup
```dart
class HotelRAGAPI {
  static const String baseUrl = 'http://your-domain:8000/api';
  
  static Future<http.Response> _post(String endpoint, Map<String, dynamic> data) async {
    return await http.post(
      Uri.parse('$baseUrl$endpoint'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(data),
    );
  }
}
```

### Query Hotels
```dart
Future<List<HotelRecommendation>> searchHotels(String query) async {
  final response = await HotelRAGAPI._post('/query', {
    'query': query,
    'top_k': 5,
    'temperature': 0.0,
  });
  
  if (response.statusCode == 200) {
    final data = jsonDecode(response.body);
    return (data['recommendations'] as List)
        .map((item) => HotelRecommendation.fromJson(item))
        .toList();
  } else {
    throw Exception('Search failed: ${response.statusCode}');
  }
}
```

### Upload Documents
```dart
Future<bool> uploadDocuments(List<File> files) async {
  var request = http.MultipartRequest('POST', Uri.parse('$baseUrl/ingest'));
  
  for (File file in files) {
    request.files.add(await http.MultipartFile.fromPath('files', file.path));
  }
  
  var response = await request.send();
  return response.statusCode == 200;
}
```

## Best Practices

1. **Error Handling**: Always check HTTP status codes
2. **Timeouts**: Set appropriate request timeouts
3. **Retry Logic**: Implement retry for transient failures  
4. **Caching**: Cache responses when appropriate
5. **Validation**: Validate input parameters client-side

## Testing

Use the interactive API documentation at `http://localhost:8000/docs` to test endpoints directly in your browser.