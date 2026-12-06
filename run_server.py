import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("=" * 60, flush=True)
print(" Starting SkinCancerMk2 v2 Clinical Decision Support Server...", flush=True)
print(" Backend: http://127.0.0.1:8000", flush=True)
print("=" * 60, flush=True)

import uvicorn
from backend.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
