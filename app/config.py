"""All settings, read from environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT / "data" / "policies"
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
GUARD_MODEL = os.getenv("GUARD_MODEL", "gemini-3.5-flash-lite")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = "policies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 4
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.55"))

MCP_URL = os.getenv("MCP_URL", "http://localhost:8000/mcp")
TICKET_DATABASE_URI = os.getenv("TICKET_DATABASE_URI", "")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base.en")
PIPER_VOICE = os.getenv("PIPER_VOICE", "en_US-lessac-medium")

MAX_QUESTION_CHARS = 1000
# Contact addresses from the policies. These are public, so they stay readable.
PUBLIC_EMAILS = ["helpdesk@meridianworks.example", "hr@meridianworks.example"]
