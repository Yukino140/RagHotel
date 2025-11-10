@echo off
REM start_server.bat - Windows batch script to start Hotel RAG services
REM This script sets up the environment and launches both FastAPI and Streamlit

echo.
echo ========================================
echo   Hotel RAG System Startup Script
echo ========================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ and try again
    pause
    exit /b 1
)

echo Python detected: 
python --version
echo.

REM Create virtual environment if it doesn't exist
if not exist venv (
    echo Creating Python virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
    echo Virtual environment created successfully
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip
echo.

REM Install requirements
echo Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    echo Please check requirements.txt and try again
    pause
    exit /b 1
)

echo Dependencies installed successfully
echo.

REM Create data directories
if not exist data mkdir data
if not exist data\vectorstore mkdir data\vectorstore

REM Copy example env file if .env doesn't exist
if not exist .env (
    if exist .env.example (
        echo Creating .env file from .env.example...
        copy .env.example .env
        echo.
        echo NOTE: You may want to modify .env file for your specific configuration
        echo.
    )
)

echo Starting services...
echo.
echo FastAPI server will start on: http://localhost:8000
echo Streamlit UI will start on: http://localhost:8501
echo.
echo Press Ctrl+C in either window to stop the services
echo.

REM Start FastAPI server in new window
echo Starting FastAPI server...
start "Hotel RAG - FastAPI Server" cmd /k "call venv\Scripts\activate.bat && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

REM Wait a moment for server to start
timeout /t 3 /nobreak >nul

REM Start Streamlit app in new window
echo Starting Streamlit UI...
start "Hotel RAG - Streamlit UI" cmd /k "call venv\Scripts\activate.bat && streamlit run streamlit_app/app.py --server.port 8501"

echo.
echo Services are starting up...
echo.
echo You can access:
echo - API Documentation: http://localhost:8000/docs
echo - Health Check: http://localhost:8000/api/health
echo - Streamlit UI: http://localhost:8501
echo.
echo Both services are running in separate windows.
echo Close those windows or press Ctrl+C to stop the services.
echo.

pause