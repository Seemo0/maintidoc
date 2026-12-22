import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=True)

DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
EXTRACTED_DIR = DATA_DIR / "extracted"
FALLBACK_DIR = DATA_DIR / "fallback_store"

PDF_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
FALLBACK_DIR.mkdir(parents=True, exist_ok=True)

PGVECTOR_URL = os.getenv("PGVECTOR_URL", "postgresql://postgres:postgres@localhost:5432/maintidoc")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:4b-instruct")
MAINTIDOC_SECRET = os.getenv("MAINTIDOC_SECRET", "maintidoc-dev-secret-key")
MCP_MAINTENANCE_URL = os.getenv("MCP_MAINTENANCE_URL", "http://127.0.0.1:24002/mcp")
MAINTENANCE_DB_PATH = DATA_DIR / "maintenance.db"

TEXT_EMBED_DIM = 384   # BAAI/bge-small-en-v1.5 (FastEmbed)
CLIP_EMBED_DIM = 512   # ViT-B-32 (open_clip)
