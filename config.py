"""
config.py — Centralised configuration for the First Responder RAG System.

Research Note:
    Configuration management is foundational to modular RAG architecture.
    Externalising all parameters supports reproducibility and peer-review
    of system behaviour — a key concern in high-stakes emergency AI deployment.
    See: Lewis et al. (2020) on RAG design principles; Endsley (1995) on
    Situational Awareness (SA) and information fidelity requirements.

Future Scalability:
    This config module is designed to accept live environment injection
    (e.g., Kubernetes ConfigMaps, AWS Parameter Store) without code changes.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ──────────────────────────────────────────────────────────
# PATH CONFIGURATION
# ──────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
LOG_DIR = BASE_DIR / "logs"

# Ensure required directories exist
VECTOR_STORE_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────
# DATA SOURCE PATHS
# ──────────────────────────────────────────────────────────

DATA_SOURCES = {
    "incidents": DATA_DIR / "incidents",
    "weather": DATA_DIR / "weather",
    "responder_reports": DATA_DIR / "responder_reports",
    "traffic": DATA_DIR / "traffic",
}

# ──────────────────────────────────────────────────────────
# CHUNKING STRATEGY
# ──────────────────────────────────────────────────────────
# Chunk size tuning balances retrieval granularity against context
# preservation. Emergency reports require overlap to maintain operational
# continuity across chunk boundaries (Gao et al., 2023).

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

# ──────────────────────────────────────────────────────────
# EMBEDDING MODEL CONFIGURATION
# ──────────────────────────────────────────────────────────
# BGE-M3 selected for multilingual capability and strong performance on
# asymmetric retrieval tasks (query ≠ document length), which matches
# the emergency query-to-report retrieval pattern.
# Alternative: sentence-transformers/all-mpnet-base-v2

EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"  # Lightweight default; upgrade to bge-m3 for production
)
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cpu")

# ──────────────────────────────────────────────────────────
# VECTOR DATABASE CONFIGURATION
# ──────────────────────────────────────────────────────────
# ChromaDB chosen for its native metadata filtering capability, which is
# critical for location/agency-scoped retrieval in emergency contexts.
# FAISS alternative available for higher-throughput deployments.

VECTOR_STORE_TYPE: str = os.getenv("VECTOR_STORE_TYPE", "chroma")  # or "faiss"
CHROMA_PERSIST_DIR: str = str(VECTOR_STORE_DIR / "chroma_db")
FAISS_INDEX_PATH: str = str(VECTOR_STORE_DIR / "faiss_index")

# ──────────────────────────────────────────────────────────
# RETRIEVAL PARAMETERS
# ──────────────────────────────────────────────────────────

TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))
# Minimum relevance for a chunk to be used as context. This is LangChain's
# relevance score for Chroma's L2 distance, 1 - d/sqrt(2), not cosine
# similarity: 0.42 corresponds to a cosine of about 0.6.
# Calibrated on this corpus with bge-small-en-v1.5: 20 in-scope questions
# scored 0.46-0.75, 16 off-topic ones 0.14-0.46 (only "What time is it?"
# reached 0.456). Questions about places outside the dataset ("incident in
# Melbourne") score like in-scope ones and are left to the prompt's
# "Insufficient data" rule. Re-calibrate when the data or embedding model changes.
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.42"))
# Maximal marginal relevance trade-off: 1.0 = pure similarity, 0.0 = max diversity.
# At 0.5 diversity pulled in unrelated chunks (a Kosciuszko log for a Dubbo
# question, displacing the Dubbo incident report); 0.7 keeps answers on topic.
MMR_LAMBDA: float = float(os.getenv("MMR_LAMBDA", "0.7"))

# ──────────────────────────────────────────────────────────
# LLM CONFIGURATION
# ──────────────────────────────────────────────────────────
# Qwen2.5-Instruct selected as primary model due to strong instruction
# following, low hallucination rate on factual tasks, and open-weight
# availability for sovereign deployment (no external API dependency).
# Research note: Qwen3 series (2025) shows improved reasoning on
# multi-step operational queries relevant to incident command workflows.

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")  # "ollama", "lmstudio" or "huggingface"
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

# LM Studio (OpenAI-compatible local server — Developer tab → Start Server)
LMSTUDIO_BASE_URL: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_MODEL: str = os.getenv("LMSTUDIO_MODEL", "qwen/qwen3-4b-thinking-2507")
LMSTUDIO_API_KEY: str = os.getenv("LMSTUDIO_API_KEY", "lm-studio")  # LM Studio ignores the value

# HuggingFace fallback
HF_MODEL_ID: str = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
HF_DEVICE_MAP: str = os.getenv("HF_DEVICE_MAP", "auto")
HF_LOAD_IN_4BIT: bool = os.getenv("HF_LOAD_IN_4BIT", "true").lower() == "true"

# Generation parameters
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
# Upper bound for one generation (local thinking models can take many minutes)
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "1800"))

# ──────────────────────────────────────────────────────────
# STREAMLIT UI CONFIGURATION
# ──────────────────────────────────────────────────────────

APP_TITLE: str = "AUS First Responder RAG — Situational Awareness System"
APP_SUBTITLE: str = "AI-Powered Emergency Decision Support | Prototype v1.0"
MAX_QUERY_LENGTH: int = 500

# ──────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE: str = str(LOG_DIR / "rag_system.log")

# ──────────────────────────────────────────────────────────
# METADATA FIELDS (used for filtering and citation)
# ──────────────────────────────────────────────────────────

METADATA_FIELDS = [
    "incident_id",
    "source_type",
    "location",
    "agency",
    "severity",
    "timestamp",
    "state",
]
