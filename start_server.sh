#!/bin/bash
# start_server.sh - Linux/macOS script to start Hotel RAG services

set -e  # Exit on any error

echo
echo "========================================"
echo "   Hotel RAG System Startup Script"
echo "========================================"
echo

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8+ and try again"
    exit 1
fi

echo "Python detected:"
python3 --version
echo

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created successfully"
    echo
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

echo "Virtual environment activated"
echo

# Upgrade pip
echo "Upgrading pip..."
python -m pip install --upgrade pip
echo

# Install requirements
echo "Installing Python dependencies..."
pip install -r requirements.txt

echo "Dependencies installed successfully"
echo

# Create data directories
mkdir -p data/vectorstore

# Copy example env file if .env doesn't exist
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    echo "Creating .env file from .env.example..."
    cp .env.example .env
    echo
    echo "NOTE: You may want to modify .env file for your specific configuration"
    echo
fi

echo "Starting services..."
echo
echo "FastAPI server will start on: http://localhost:8000"
echo "Streamlit UI will start on: http://localhost:8501"
echo

# Function to kill background processes on exit
cleanup() {
    echo
    echo "Shutting down services..."
    jobs -p | xargs -r kill
    exit
}

# Set up signal handlers
trap cleanup SIGINT SIGTERM

# Start FastAPI server in background
echo "Starting FastAPI server..."
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &
FASTAPI_PID=$!

# Wait a moment for server to start
sleep 3

# Start Streamlit app in background
echo "Starting Streamlit UI..."
streamlit run streamlit_app/app.py --server.port 8501 &
STREAMLIT_PID=$!

echo
echo "Services are running:"
echo "- API Documentation: http://localhost:8000/docs"
echo "- Health Check: http://localhost:8000/api/health"
echo "- Streamlit UI: http://localhost:8501"
echo
echo "Press Ctrl+C to stop both services"
echo

# Wait for background processes
wait $FASTAPI_PID $STREAMLIT_PID