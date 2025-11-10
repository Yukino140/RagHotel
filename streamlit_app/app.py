"""
Streamlit testing application for the Hotel RAG system.
Provides a user-friendly interface for testing document ingestion and queries.
"""

import streamlit as st
import requests
import json
import os
import zipfile
import tempfile
from typing import List, Dict, Any
import pandas as pd


# Configuration
API_BASE_URL = "http://localhost:8000/api"

st.set_page_config(
    page_title="Hotel RAG Tester",
    page_icon="🏨",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stAlert > div {
    border-radius: 5px;
}
.hotel-card {
    border: 1px solid #ddd;
    border-radius: 5px;
    padding: 10px;
    margin: 10px 0;
    background-color: #f9f9f9;
}
.score-badge {
    background-color: #007bff;
    color: white;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.8em;
}
.highlight-badge {
    background-color: #28a745;
    color: white;
    padding: 2px 6px;
    border-radius: 8px;
    font-size: 0.7em;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)


def check_api_connection():
    """Check if the API server is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def upload_files_to_api(uploaded_files):
    """Upload files to the ingestion API."""
    files = []
    for uploaded_file in uploaded_files:
        files.append(("files", (uploaded_file.name, uploaded_file.read(), uploaded_file.type)))
    
    try:
        response = requests.post(f"{API_BASE_URL}/ingest", files=files, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"HTTP {response.status_code}: {response.text}"}
            
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API server. Make sure it's running on http://localhost:8000"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The server may be busy processing documents."}
    except Exception as e:
        return {"error": str(e)}


def query_api(query: str, top_k: int = 5, temperature: float = 0.0):
    """Send a query to the RAG API."""
    try:
        payload = {
            "query": query,
            "top_k": top_k,
            "temperature": temperature
        }
        response = requests.post(f"{API_BASE_URL}/query", json=payload, timeout=60)
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"HTTP {response.status_code}: {response.text}"}
            
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API server. Make sure it's running on http://localhost:8000"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The query may be too complex."}
    except Exception as e:
        return {"error": str(e)}


def get_raw_retrieval(query: str, top_k: int = 5):
    """Get raw retrieval results for debugging."""
    try:
        payload = {
            "query": query,
            "top_k": top_k
        }
        response = requests.post(f"{API_BASE_URL}/retrieve", json=payload)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def get_system_status():
    """Get system status information."""
    try:
        response = requests.get(f"{API_BASE_URL}/models")
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def display_hotel_recommendation(rec: Dict[str, Any], index: int):
    """Display a hotel recommendation in a nice format."""
    st.markdown(f"""
    <div class="hotel-card">
        <h4>🏨 {rec['hotel_name']} <span class="score-badge">Score: {rec['score']:.3f}</span></h4>
    """, unsafe_allow_html=True)
    
    if rec['highlights']:
        st.markdown("**Highlights:**")
        highlights_html = " ".join([f'<span class="highlight-badge">{h}</span>' for h in rec['highlights']])
        st.markdown(highlights_html, unsafe_allow_html=True)
    
    if rec['source_chunks']:
        with st.expander(f"Source Information ({len(rec['source_chunks'])} chunks)"):
            for chunk in rec['source_chunks']:
                st.write(f"**Document:** {chunk['doc_id']}")
                st.write(f"**Text:** {chunk['text_snippet']}")
                if chunk['metadata']:
                    st.json(chunk['metadata'])
    
    st.markdown("</div>", unsafe_allow_html=True)


def main():
    st.title("🏨 Hotel RAG System Tester")
    st.markdown("Test the Hotel Recommendation RAG system with document upload and queries.")
    
    # Check API connection
    if not check_api_connection():
        st.error("❌ Cannot connect to the API server. Make sure it's running on http://localhost:8000")
        st.info("💡 Run `python -m app.main` or use the start_server.bat script")
        return
    
    st.success("✅ Connected to API server")
    
    # Sidebar for system status
    with st.sidebar:
        st.header("🔧 System Status")
        if st.button("Refresh Status"):
            st.rerun()
        
        status_data = get_system_status()
        if "error" not in status_data:
            st.write("**LLM Model:**")
            st.write(f"- Name: {status_data['llm']['name']}")
            st.write(f"- Status: {status_data['llm']['status']}")
            st.write(f"- Device: {status_data['llm']['device']}")
            
            st.write("**Embedding Model:**")
            st.write(f"- Name: {status_data['embedding']['name']}")
            st.write(f"- Status: {status_data['embedding']['status']}")
            
            st.write("**Vector Store:**")
            st.write(f"- Status: {status_data['vectorstore_status']}")
        else:
            st.error(f"Error: {status_data['error']}")
    
    # Main interface tabs
    tab1, tab2, tab3 = st.tabs(["📁 Document Ingestion", "💬 Chat Interface", "🔍 API Testing"])
    
    with tab1:
        st.header("📁 Document Ingestion")
        st.write("Upload hotel documents to build the knowledge base.")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Choose hotel documents",
            accept_multiple_files=True,
            type=['txt', 'md', 'pdf', 'docx', 'zip'],
            help="Upload PDF, TXT, MD, DOCX files, or ZIP archives containing multiple documents"
        )
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            if st.button("📤 Upload Documents", disabled=not uploaded_files):
                if uploaded_files:
                    with st.spinner("Uploading and processing documents..."):
                        result = upload_files_to_api(uploaded_files)
                        
                        if "error" in result:
                            st.error(f"❌ Upload failed: {result['error']}")
                        elif result is None:
                            st.error("❌ Upload failed: No response from server")
                        else:
                            # Safely access result fields with defaults
                            success = result.get('success', False)
                            ingested_count = result.get('ingested_chunks_count', 0)
                            failed_files = result.get('failed_files', [])
                            
                            if success:
                                st.success(f"✅ Successfully ingested {ingested_count} document chunks")
                            else:
                                st.warning("⚠️ Upload completed with issues")
                            
                            if failed_files:
                                st.error("❌ Failed files:")
                                for failed_file in failed_files:
                                    st.write(f"- {failed_file}")
        
        with col2:
            if uploaded_files:
                st.write(f"**Selected files ({len(uploaded_files)}):**")
                for file in uploaded_files:
                    st.write(f"- {file.name} ({file.size} bytes)")
    
    with tab2:
        st.header("💬 Chat Interface")
        st.write("Ask questions about hotels and get AI-powered recommendations.")
        
        # Query input
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            query = st.text_input(
                "Ask about hotels:",
                placeholder="I want a sunny place with good food and a beach view, budget medium, family friendly",
                help="Describe your hotel preferences"
            )
        
        with col2:
            top_k = st.selectbox("Results", [3, 5, 7, 10], index=1)
        
        with col3:
            temperature = st.selectbox("Temperature", [0.0, 0.1, 0.2, 0.5], index=0)
        
        if st.button("🔍 Get Recommendations", disabled=not query.strip()):
            if query.strip():
                with st.spinner("Searching hotels and generating recommendations..."):
                    result = query_api(query, top_k, temperature)
                    
                    if "error" in result:
                        st.error(f"❌ Query failed: {result['error']}")
                    else:
                        # Display AI answer
                        st.markdown("### 🤖 AI Recommendation")
                        st.markdown(result['answer'])
                        
                        # Display recommendations
                        if result['recommendations']:
                            st.markdown("### 🏨 Hotel Details")
                            for i, rec in enumerate(result['recommendations']):
                                display_hotel_recommendation(rec, i)
                        else:
                            st.info("No hotel recommendations found. Try a different query or ensure documents are ingested.")
                        
                        # Show metadata
                        with st.expander("🔍 Query Metadata"):
                            st.json(result['metadata'])
        
        # Sample queries
        st.markdown("### 💡 Sample Queries")
        sample_queries = [
            "I want a luxury hotel with spa and sea view",
            "Budget-friendly family hotel with pool near the beach",
            "Romantic adults-only hotel with good restaurant",
            "Business hotel with conference facilities",
            "Pet-friendly hotel with garden and parking"
        ]
        
        for i, sample in enumerate(sample_queries):
            if st.button(f"Try: {sample}", key=f"sample_{i}"):
                st.rerun()  # This would set the query, but we'll just show it
    
    with tab3:
        st.header("🔍 API Testing")
        st.write("Test individual API endpoints and view raw responses.")
        
        # API endpoint selector
        endpoint = st.selectbox(
            "Select Endpoint",
            ["/health", "/models", "/query", "/retrieve", "/status"]
        )
        
        if endpoint == "/health":
            if st.button("Test Health Endpoint"):
                try:
                    response = requests.get(f"{API_BASE_URL}/health")
                    st.code(response.text, language="json")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        elif endpoint == "/models":
            if st.button("Test Models Endpoint"):
                try:
                    response = requests.get(f"{API_BASE_URL}/models")
                    st.code(response.text, language="json")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        elif endpoint == "/query":
            test_query = st.text_input("Test Query", "luxury hotel with spa")
            test_top_k = st.number_input("Top K", 1, 10, 5)
            test_temp = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
            
            if st.button("Test Query Endpoint") and test_query:
                try:
                    payload = {
                        "query": test_query,
                        "top_k": test_top_k,
                        "temperature": test_temp
                    }
                    response = requests.post(f"{API_BASE_URL}/query", json=payload)
                    st.code(response.text, language="json")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        elif endpoint == "/retrieve":
            retrieve_query = st.text_input("Retrieve Query", "beach hotel")
            retrieve_k = st.number_input("Retrieve K", 1, 10, 5)
            
            if st.button("Test Retrieve Endpoint") and retrieve_query:
                try:
                    payload = {
                        "query": retrieve_query,
                        "top_k": retrieve_k
                    }
                    response = requests.post(f"{API_BASE_URL}/retrieve", json=payload)
                    st.code(response.text, language="json")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        elif endpoint == "/status":
            if st.button("Test Status Endpoint"):
                try:
                    response = requests.get(f"{API_BASE_URL}/status")
                    st.code(response.text, language="json")
                except Exception as e:
                    st.error(f"Error: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("🏨 **Hotel RAG System** - Powered by LangChain, FastAPI, and Streamlit")


if __name__ == "__main__":
    main()