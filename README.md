# 🚨 First Responder RAG — Situational Awareness System

**AI-Powered Emergency Decision Support | Research Prototype v1.0**

---

## Overview

This prototype demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline designed to support Australian first responders with real-time situational awareness during emergency operations.

The system answers operational questions from incident commanders, field responders, and emergency coordinators by retrieving relevant documents (incident reports, weather bulletins, traffic data, responder logs) and generating grounded, cited responses using a local Qwen language model.

### Intended Users
- NSW RFS Incident Commanders
- SES Emergency Coordinators
- Fire and Rescue NSW Sector Commanders
- NSW Police Forward Command
- NSW Ambulance Service Operations

### Example Use Cases
| Query | Relevant Data Sources |
|---|---|
| "What roads are closed near Dubbo?" | Traffic Status, Incident Reports |
| "Summarise flood response in the Hawkesbury" | Incident Reports, Responder Logs, Weather |
| "What agencies are deployed at Kooragang?" | Incident Reports, Responder Logs |
| "Identify emerging fire risks in the Hunter" | Weather Bulletins, Incident Reports |
| "Which units are running low on fuel/equipment?" | Responder Logs |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT FRONTEND (app.py)                  │
│    Query Input │ Filters │ Mode Selection │ Result Display       │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RAG CHAIN (rag/chains.py)                    │
│          Orchestrates: Retrieve → Format → Generate             │
└────────┬────────────────────┬────────────────────┬─────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌────────────────┐  ┌─────────────────┐  ┌─────────────────────┐
│  RETRIEVER     │  │   PROMPTS       │  │     LLM             │
│  (retriever.py)│  │   (prompts.py)  │  │     (llm.py)        │
│                │  │                 │  │                     │
│  Similarity    │  │  Situational    │  │  Ollama / HF        │
│  Search +      │  │  Awareness      │  │  Qwen2.5-Instruct   │
│  Metadata      │  │  Risk Analysis  │  │  7B parameter       │
│  Filtering     │  │  Agency Summary │  │                     │
└────────┬───────┘  └─────────────────┘  └─────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    VECTOR STORE                                 │
│           ChromaDB (default) │ FAISS (alternative)             │
│           BGE-small-en-v1.5 Embeddings                         │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                           │
│    Loader → Chunking → Embedding → Persist                      │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SOURCES                                 │
│  data/incidents/    │  data/weather/    │  data/traffic/        │
│  data/responder_reports/  (JSON + CSV)                          │
└─────────────────────────────────────────────────────────────────┘
```

### Module Breakdown

| Module | Purpose |
|---|---|
| `app.py` | Streamlit UI — query interface, filters, result display |
| `config.py` | Centralised configuration from `.env` |
| `ingestion/loader.py` | Load JSON/CSV data into LangChain Documents |
| `ingestion/chunking.py` | Recursive chunking with metadata preservation |
| `ingestion/embeddings.py` | BGE embedding generation and vector store management |
| `rag/retriever.py` | Similarity search with metadata filtering |
| `rag/prompts.py` | Grounded prompt templates (3 modes) |
| `rag/chains.py` | End-to-end RAG pipeline execution |
| `models/llm.py` | LLM abstraction (Ollama / HuggingFace) |
| `multimodal/image_stub.py` | Placeholder for drone/satellite image integration |
| `multimodal/audio_stub.py` | Placeholder for radio/dispatch audio transcription |
| `utils/logging.py` | Structured logging with file and console output |

---

## Installation

### Prerequisites

- Python 3.11 or higher
- [Ollama](https://ollama.ai) installed and running (for LLM inference)
- Git

### Step 1: Clone and install dependencies

```bash
git clone <repository-url>
cd ragproject

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure environment

```bash
cp .env.example .env
# Edit .env if needed — defaults should work for Ollama setup
```

### Step 3: Pull the Qwen model via Ollama

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.ai/install.sh | sh

# Start Ollama server
ollama serve &

# Pull Qwen2.5 model (7B instruct — ~4.7GB download)
ollama pull qwen2.5:7b-instruct

# Lighter alternative (3B — ~2GB, faster, less capable)
# ollama pull qwen2.5:3b-instruct
```

### Step 4: Run the application

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`

---

## Running Locally

### First-Time Initialisation

1. Open the app in your browser
2. Click **"INITIALISE SYSTEM"** in the left sidebar
3. The system will:
   - Load ~50+ synthetic emergency documents
   - Generate and cache vector embeddings (first run: 1-2 minutes)
   - Connect to the local Ollama LLM
4. System status changes to **✅ SYSTEM ONLINE**

### Querying the System

1. Type a query in the text area (or click an example query)
2. Optionally set filters: Location, Agency, Severity
3. Select query mode (Situational Awareness / Risk Prediction / Agency Deployment)
4. Click **SUBMIT QUERY**

### Example Queries for Testing

```
"What operational risks exist near Dubbo?"
"Summarise flood response activity in NSW."
"List closed roads affecting responders."
"Provide agency deployment status in the Hunter Valley."
"What evacuation zones are currently active in NSW?"
"Identify emerging hazards based on current weather conditions."
"Which responder units are reporting equipment or resource shortfalls?"
"What chemical hazards are present in active incidents?"
```

---

## HuggingFace Alternative (Offline, No Ollama)

If Ollama is not available, use the HuggingFace backend:

```bash
# In .env, set:
LLM_PROVIDER=huggingface
HF_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
HF_LOAD_IN_4BIT=true   # Requires GPU/bitsandbytes for 4-bit

# Install extra dependencies
pip install accelerate bitsandbytes

# Run app as normal
streamlit run app.py
```

**Note:** First run will download the model (~14GB full, ~4GB in 4-bit). Subsequent runs use the local cache.

---

## Data Structure

The system uses synthetic Australian emergency data across 4 categories:

```
data/
├── incidents/
│   └── incidents.json          # 15 incident reports (bushfire, flood, HAZMAT, etc.)
├── weather/
│   └── weather_bulletins.json  # 10 BOM-style weather bulletins
├── traffic/
│   └── traffic_status.csv      # 23 road closure/status records
└── responder_reports/
    └── responder_logs.json     # 10 field responder operational logs
```

Total: ~58 synthetic records covering NSW emergency scenarios in Sydney, Newcastle, Dubbo, Wagga Wagga, Armidale, Broken Hill, Thredbo, and regional areas.

---

## Research Context

### RAG Rationale

Retrieval-Augmented Generation (Lewis et al., 2020) addresses the key limitations of standalone LLMs for emergency decision support:

1. **No hallucination on unknown facts**: LLM is constrained to retrieved context
2. **Updateable knowledge**: New incident reports are indexed without retraining
3. **Source traceability**: Every claim is cited to a specific document
4. **Domain grounding**: Emergency terminology and operational data remain accurate

### Situational Awareness Framework

The system architecture is informed by Endsley's (1995) three-level SA model:
- **Level 1 (Perception)**: Document retrieval — what facts exist?
- **Level 2 (Comprehension)**: Context injection + LLM synthesis — what do they mean?
- **Level 3 (Projection)**: Risk prediction prompt mode — what will happen next?

### References (APA 7th)

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.

Endsley, M. R. (1995). Toward a theory of situation awareness in dynamic systems. *Human Factors, 37*(1), 32–64. https://doi.org/10.1518/001872095779049543

Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., & Wang, H. (2023). Retrieval-augmented generation for large language models: A survey. *arXiv preprint arXiv:2312.10997*.

Shi, W., Min, S., Yasunaga, M., Seo, M., James, R., Lewis, M., Zettlemoyer, L., & Yih, W. T. (2023). REPLUG: Retrieval-augmented language model pre-training. *arXiv preprint arXiv:2301.12652*.

---

## Future Multimodal Roadmap

### Phase 2 — Visual Intelligence (6-12 months)
- [ ] Drone feed integration (DJI Enterprise SDK, DroneShield API)
- [ ] Satellite imagery analysis (Geoscience Australia DEA API, Sentinel-2)
- [ ] CCTV snapshot indexing via VLM (Qwen-VL or LLaVA)
- [ ] Fire perimeter mapping from aerial imagery
- [ ] Cross-modal retrieval: text queries retrieve relevant images

### Phase 3 — Audio Intelligence (12-18 months)
- [ ] Radio dispatch transcription (OpenAI Whisper)
- [ ] Triple-zero call analysis with speaker diarisation (pyannote.audio)
- [ ] Automated CAD record generation from audio
- [ ] Responder voice note indexing

### Phase 4 — Real-Time Data Integration (18-24 months)
- [ ] BOM API live weather feed ingestion
- [ ] Transport for NSW live traffic API
- [ ] NSW Incident Alerting System (IAS) feed
- [ ] Geospatial GIS layer integration (ArcGIS / QGIS)
- [ ] Streaming vector index updates (Kafka consumer)
- [ ] Drone telemetry live ingestion

### Phase 5 — Production Hardening
- [ ] Role-based access control (RBAC) by agency
- [ ] Audit trail for all AI-assisted decisions (compliance)
- [ ] Fine-tuning on Australian emergency management corpora
- [ ] Multi-agent coordination for multi-incident scenarios
- [ ] Integration with WebEOC / AIIMS 4 incident management systems

---

## Limitations and Caveats

> ⚠️ **This is a research prototype for demonstration purposes only.**

1. **Synthetic data**: All incident, weather, traffic, and responder data is fabricated. Real operational deployment requires integration with live agency data feeds.
2. **No real-time updates**: The vector index is static. Production systems require streaming ingestion pipelines.
3. **LLM can still hallucinate**: Despite grounding constraints, Qwen may occasionally blend retrieved facts with parametric memory. Always verify critical information with official sources.
4. **No security layer**: The prototype has no authentication, encryption, or access control. Production deployment requires agency-grade security hardening.
5. **CPU inference latency**: LLM generation on CPU may take 5-30 seconds. Production deployment should use GPU-equipped inference servers.

---

## Project Structure

```
ragproject/
├── app.py                      # Streamlit application entry point
├── config.py                   # Centralised configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── README.md                   # This file
│
├── data/
│   ├── incidents/
│   │   └── incidents.json      # Synthetic incident reports
│   ├── weather/
│   │   └── weather_bulletins.json
│   ├── traffic/
│   │   └── traffic_status.csv
│   └── responder_reports/
│       └── responder_logs.json
│
├── ingestion/
│   ├── __init__.py
│   ├── loader.py               # Document loading and metadata extraction
│   ├── chunking.py             # Recursive text chunking
│   └── embeddings.py           # Vector embedding and store management
│
├── rag/
│   ├── __init__.py
│   ├── retriever.py            # Similarity search with metadata filtering
│   ├── prompts.py              # Grounded prompt templates (3 modes)
│   └── chains.py               # End-to-end RAG pipeline
│
├── models/
│   ├── __init__.py
│   └── llm.py                  # LLM abstraction (Ollama / HuggingFace)
│
├── multimodal/
│   ├── __init__.py
│   ├── image_stub.py           # Future: drone/satellite image integration
│   └── audio_stub.py           # Future: radio/dispatch audio transcription
│
├── utils/
│   ├── __init__.py
│   └── logging.py              # Structured logging
│
├── vector_store/               # Auto-created on first run
│   └── chroma_db/              # Persisted ChromaDB index
└── logs/
    └── rag_system.log          # System log file
```

---

## Contributing

This is a research prototype. Issues and pull requests welcome for:
- Additional data domains (hospital capacity, resource logistics)
- Improved prompt templates for specific operational scenarios
- Performance benchmarks against RAG evaluation frameworks (RAGAS, TruLens)
- Integration with real Australian emergency data APIs

---

*Developed for AI + Emergency Management research. Prototype v1.0 — May 2025.*
