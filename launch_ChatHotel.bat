@echo off
REM ChatHotel Launch Script
REM This script activates the ChatHotel virtual environment and starts the Hotel RAG services

echo.
echo ========================================
echo      ChatHotel RAG System Launcher
echo ========================================
echo.

REM Check if we're in the right directory
if not exist "ChatHotel" (
    echo ERROR: ChatHotel virtual environment not found!
    echo Make sure you're running this from the hotel-rag directory
    pause
    exit /b 1
)

if not exist "requirements.txt" (
    echo ERROR: requirements.txt not found!
    echo Make sure you're running this from the hotel-rag directory
    pause
    exit /b 1
)

REM Activate ChatHotel virtual environment
echo Activating ChatHotel virtual environment...
call ChatHotel\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate ChatHotel virtual environment
    pause
    exit /b 1
)

echo ChatHotel virtual environment activated
echo.

REM Create data directories if they don't exist
if not exist data mkdir data
if not exist data\vectorstore mkdir data\vectorstore

REM Copy example env file if .env doesn't exist
if not exist .env (
    if exist .env.example (
        echo Creating .env file from .env.example...
        copy .env.example .env
        echo.
        echo NOTE: You may want to modify .env file for your configuration
        echo.
    )
)

echo Starting ChatHotel services...
echo.
echo FastAPI server will start on: http://localhost:8000
echo Streamlit UI will start on: http://localhost:8501
echo.
echo Press Ctrl+C in either window to stop the services
echo.

REM Start FastAPI server in new window
echo Starting FastAPI server...
start "ChatHotel - FastAPI Server" cmd /k "call ChatHotel\Scripts\activate.bat && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

REM Wait a moment for server to start
timeout /t 3 /nobreak >nul

REM Start Streamlit app in new window
echo Starting Streamlit UI...
start "ChatHotel - Streamlit UI" cmd /k "call ChatHotel\Scripts\activate.bat && streamlit run streamlit_app/app.py --server.port 8501"

echo.
echo ChatHotel services are starting up...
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