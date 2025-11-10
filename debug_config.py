#!/usr/bin/env python3

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("=== Environment Variables Debug ===")
print(f"MODEL_PATH: {os.getenv('MODEL_PATH', 'NOT SET')}")
print(f"VECTOR_STORE_PATH: {os.getenv('VECTOR_STORE_PATH', 'NOT SET')}")
print(f"PATH (first 100 chars): {os.getenv('PATH', 'NOT SET')[:100]}...")

print("\n=== All environment variables containing 'PATH' ===")
for key, value in os.environ.items():
    if 'PATH' in key.upper():
        if key.upper() == 'PATH':
            print(f"{key}: {value[:100]}...")
        else:
            print(f"{key}: {value}")

print("\n=== Config Import Test ===")
try:
    from app.core.config import config
    print(f"Model path: {config.model.path}")
    print(f"Vector store path: {config.vectorstore.path}")
    print("✓ Config loaded successfully")
except Exception as e:
    print(f"✗ Config import failed: {e}")
    import traceback
    traceback.print_exc()