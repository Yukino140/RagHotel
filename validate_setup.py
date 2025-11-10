"""
Project validation script for Hotel RAG system.
Runs basic checks to ensure the system is properly set up.
"""

import os
import sys
import importlib
import subprocess
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version < (3, 8):
        print("❌ Python 3.8+ required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def check_required_files():
    """Check if all required files exist."""
    required_files = [
        "requirements.txt",
        "app/main.py",
        "app/core/config.py",
        "app/rag/__init__.py",
        "streamlit_app/app.py",
        "sample_data",
        "tests/__init__.py",
        ".env.example"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    
    print("✅ All required files present")
    return True

def check_sample_data():
    """Check if sample data exists and is valid."""
    sample_dir = Path("sample_data")
    if not sample_dir.exists():
        print("❌ Sample data directory not found")
        return False
    
    md_files = list(sample_dir.glob("*.md"))
    if len(md_files) < 10:
        print(f"❌ Expected at least 10 sample hotel files, found {len(md_files)}")
        return False
    
    print(f"✅ Found {len(md_files)} sample hotel documents")
    return True

def check_dependencies():
    """Check if key dependencies can be imported."""
    required_packages = [
        "fastapi",
        "uvicorn",
        "langchain",
        "transformers", 
        "sentence_transformers",
        "faiss",
        "streamlit",
        "pydantic"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            # Handle special cases
            if package == "faiss":
                importlib.import_module("faiss")
            else:
                importlib.import_module(package.replace("-", "_"))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages available")
    return True

def check_app_imports():
    """Check if the app modules can be imported."""
    try:
        # Add current directory to path for imports
        sys.path.insert(0, str(Path.cwd()))
        
        # Try to import key modules
        from app.core.config import config
        from app.core.models import QueryRequest
        
        print("✅ App modules import successfully")
        return True
    except ImportError as e:
        print(f"❌ Failed to import app modules: {e}")
        return False

def check_config():
    """Check if configuration is valid."""
    try:
        from app.core.config import config
        
        # Check basic config properties
        assert hasattr(config, 'model')
        assert hasattr(config, 'vectorstore') 
        assert hasattr(config, 'api')
        
        print("✅ Configuration is valid")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def run_basic_tests():
    """Run a basic subset of tests."""
    try:
        # Try to run a simple test
        result = subprocess.run([
            sys.executable, "-m", "pytest", 
            "tests/test_ingest.py::TestHotelMetadataExtractor::test_extract_hotel_name", 
            "-v"
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("✅ Basic tests pass")
            return True
        else:
            print("❌ Basic tests failed:")
            print(result.stdout)
            print(result.stderr)
            return False
    except subprocess.TimeoutExpired:
        print("❌ Tests timed out")
        return False
    except Exception as e:
        print(f"❌ Could not run tests: {e}")
        return False

def check_ports():
    """Check if required ports are available."""
    import socket
    
    ports_to_check = [8000, 8501]
    busy_ports = []
    
    for port in ports_to_check:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(('localhost', port))
        sock.close()
        
        if result == 0:
            busy_ports.append(port)
    
    if busy_ports:
        print(f"⚠️  Ports in use: {busy_ports}")
        print("   You may need to stop existing services or use different ports")
        return False
    
    print("✅ Required ports (8000, 8501) are available")
    return True

def main():
    """Run all validation checks."""
    print("🏨 Hotel RAG System Validation")
    print("=" * 40)
    
    checks = [
        ("Python Version", check_python_version),
        ("Required Files", check_required_files),
        ("Sample Data", check_sample_data),
        ("Dependencies", check_dependencies),
        ("App Imports", check_app_imports),
        ("Configuration", check_config),
        ("Port Availability", check_ports),
        ("Basic Tests", run_basic_tests),
    ]
    
    passed = 0
    total = len(checks)
    
    for name, check_func in checks:
        print(f"\nChecking {name}...")
        try:
            if check_func():
                passed += 1
            else:
                print(f"   Check failed: {name}")
        except Exception as e:
            print(f"   Check error: {name} - {e}")
    
    print("\n" + "=" * 40)
    print(f"Validation Results: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 System is ready! You can now run:")
        print("   Windows: start_server.bat")
        print("   Linux:   ./start_server.sh")
        return True
    else:
        print("❌ Please fix the issues above before running the system")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)