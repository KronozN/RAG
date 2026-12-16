"""
app.py — Streamlit Frontend for the First Responder RAG Situational Awareness System.

Research Note:
    This interface implements a lightweight decision support dashboard
    following the principles of ecological interface design (Vicente &
    Rasmussen, 1992) — exposing the structural complexity of the operational
    environment in a form that matches responder cognitive models.

    The separation of retrieved context from generated answer addresses the
    'automation bias' risk (Parasuraman & Riley, 1997) by keeping the
    human operator informed of the evidence base underlying AI outputs,
    enabling critical evaluation rather than passive acceptance.

    Interface Design Principles Applied:
    1. Source transparency — retrieved documents always displayed
    2. Latency visibility — pipeline timing shown for trust calibration
    3. Filter controls — responder can scope queries to relevant context
    4. Mode selection — different prompt strategies for different query types

    Future Extension:
        - Real-time streaming token output (st.write_stream)
        - Map visualisation of incident locations (st.map / Folium)
        - Multi-turn conversational memory (session state history)
        - Live data refresh controls (BOM API, Traffic API)
        - Export briefing to PDF/Word for incident log
"""

import html
import time
import streamlit as st

# Page configuration — must be first Streamlit call
st.set_page_config(
    page_title="First Responder RAG | Situational Awareness",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────
# IMPORTS (after page config)
# ──────────────────────────────────────────────────────────
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    APP_TITLE,
    APP_SUBTITLE,
    TOP_K_RESULTS,
    MAX_QUERY_LENGTH,
    LLM_PROVIDER,
    OLLAMA_MODEL,
    LMSTUDIO_MODEL,
    HF_MODEL_ID,
    EMBEDDING_MODEL,
    VECTOR_STORE_TYPE,
    LOG_FILE,
    LOG_LEVEL,
)
from utils.logging import get_logger
from ingestion.loader import load_all_documents
from ingestion.chunking import chunk_documents
from ingestion.embeddings import get_embedding_model, build_vector_store
from models.llm import load_model, strip_reasoning
from rag.chains import run_rag_chain

LLM_DISPLAY = {
    "ollama": f"Ollama · {OLLAMA_MODEL}",
    "lmstudio": f"LM Studio · {LMSTUDIO_MODEL}",
    "huggingface": f"HuggingFace · {HF_MODEL_ID}",
}.get(LLM_PROVIDER, LLM_PROVIDER)

EXAMPLE_QUERIES = [
    "What operational risks exist near Dubbo?",
    "Summarise flood response activity in NSW.",
    "List closed roads affecting responders.",
    "Provide agency deployment status in the Hunter Valley.",
    "What evacuation zones are currently active?",
    "Identify emerging hazards based on current weather conditions.",
    "Which responder units are reporting equipment or resource shortfalls?",
    "What chemical hazards are present in active incidents?",
]

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)


# ──────────────────────────────────────────────────────────
# CUSTOM CSS — Emergency operations aesthetic
# ──────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

    :root {
        --emergency-red: #e63946;
        --alert-amber: #f4a261;
        --safe-green: #2a9d8f;
        --ops-blue: #1d3557;
        --surface: #0d1117;
        --surface-2: #161b22;
        --border: #30363d;
        --text-primary: #e6edf3;
        --text-secondary: #8b949e;
        --font-mono: 'JetBrains Mono', monospace;
    }

    .stApp {
        background-color: var(--surface);
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }

    /* Header banner */
    .app-header {
        background: linear-gradient(135deg, #1d3557 0%, #0d1117 100%);
        border-bottom: 2px solid var(--emergency-red);
        padding: 1.2rem 2rem;
        margin-bottom: 1.5rem;
        border-radius: 8px;
    }

    .app-title {
        font-family: var(--font-mono);
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--emergency-red);
        letter-spacing: 0.05em;
        margin: 0;
    }

    .app-subtitle {
        font-size: 0.8rem;
        color: var(--text-secondary);
        font-family: var(--font-mono);
        margin: 0.2rem 0 0 0;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    /* Status indicators */
    .status-active {
        display: inline-block;
        width: 8px;
        height: 8px;
        background: var(--emergency-red);
        border-radius: 50%;
        animation: pulse 1.5s infinite;
        margin-right: 6px;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }

    /* Answer box */
    .answer-box {
        background: var(--surface-2);
        border: 1px solid var(--border);
        border-left: 4px solid var(--safe-green);
        border-radius: 6px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        font-size: 0.92rem;
        line-height: 1.7;
    }

    /* Source citation chips */
    .source-chip {
        display: inline-block;
        background: rgba(29, 53, 87, 0.6);
        border: 1px solid #30363d;
        border-radius: 4px;
        padding: 0.2rem 0.6rem;
        font-family: var(--font-mono);
        font-size: 0.72rem;
        color: var(--alert-amber);
        margin: 0.2rem 0.2rem 0.2rem 0;
    }

    /* Context document card */
    .context-card {
        background: var(--surface-2);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-family: var(--font-mono);
        font-size: 0.75rem;
        color: var(--text-secondary);
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Metric cards */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 0.5rem 0;
    }

    .metric-card {
        background: var(--surface-2);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.6rem 1rem;
        flex: 1;
        text-align: center;
    }

    .metric-value {
        font-family: var(--font-mono);
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--safe-green);
    }

    .metric-label {
        font-size: 0.7rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Severity badges */
    .severity-extreme { color: #e63946; font-weight: 700; }
    .severity-high { color: #f4a261; font-weight: 600; }
    .severity-medium { color: #e9c46a; font-weight: 500; }
    .severity-low { color: #2a9d8f; }

    /* Sidebar */
    .sidebar-section {
        font-family: var(--font-mono);
        font-size: 0.7rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        padding: 0.3rem 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 0.5rem;
    }

    /* Query examples */
    .query-example {
        background: rgba(29, 53, 87, 0.4);
        border: 1px solid #30363d;
        border-radius: 4px;
        padding: 0.4rem 0.6rem;
        font-size: 0.8rem;
        cursor: pointer;
        margin: 0.2rem 0;
        color: var(--text-secondary);
    }

    div[data-testid="stHorizontalBlock"] { gap: 1rem; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────
# SESSION STATE MANAGEMENT
# ──────────────────────────────────────────────────────────

def init_session_state():
    """Initialise Streamlit session state with default values."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "llm" not in st.session_state:
        st.session_state.llm = None
    if "system_ready" not in st.session_state:
        st.session_state.system_ready = False
    if "doc_count" not in st.session_state:
        st.session_state.doc_count = 0
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "query_history" not in st.session_state:
        st.session_state.query_history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "query_text" not in st.session_state:
        st.session_state.query_text = ""


def use_example_query(query: str):
    """Button callback: put an example query into the query box."""
    st.session_state.query_text = query


def clear_query():
    """Button callback: clear the query box and the last result."""
    st.session_state.query_text = ""
    st.session_state.last_result = None


@st.cache_data(show_spinner=False)
def get_filter_options() -> dict[str, list[str]]:
    """
    Filter choices taken from the data itself, so the sidebar never offers
    an agency or place that no document carries.
    """
    docs = load_all_documents()
    agencies = sorted({d.metadata.get("agency", "") for d in docs} - {"", "Unknown"})
    places: set[str] = set()
    for d in docs:
        meta = d.metadata
        if meta.get("source_type") == "incident_report":
            places.add(meta.get("location", ""))
        elif meta.get("source_type") == "traffic_status":
            places.update(meta.get("location", "").split(" - "))
    return {
        "agencies": agencies,
        "places": sorted(p for p in places if p and p != "Unknown"),
    }


@st.cache_resource(show_spinner=False)
def load_rag_system():
    """
    Load and cache the full RAG system (documents, embeddings, vector store, LLM).

    Cached with st.cache_resource to avoid reloading on every Streamlit rerun.
    Returns tuple of (vector_store, llm, doc_count, chunk_count) or raises error.
    """
    logger.info("Initialising RAG system components...")

    with st.spinner("📄 Loading operational documents..."):
        documents = load_all_documents()

    if not documents:
        raise RuntimeError(
            "No documents loaded. Ensure the /data directories contain valid files."
        )

    with st.spinner(f"✂️ Chunking {len(documents)} documents..."):
        chunks = chunk_documents(documents)

    with st.spinner("🧠 Loading embedding model..."):
        embed_model = get_embedding_model()

    with st.spinner("🗄️ Building vector index (first run may take 1-2 minutes)..."):
        vector_store = build_vector_store(chunks, embed_model)

    with st.spinner("🤖 Loading language model..."):
        llm = load_model()

    logger.info(
        f"RAG system ready: {len(documents)} docs, {len(chunks)} chunks."
    )
    # Count source records only; generated roll-up summaries are not records
    record_count = sum(
        d.metadata.get("source_type") != "operational_summary" for d in documents
    )
    return vector_store, llm, record_count, len(chunks)


# ──────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────

def render_sidebar():
    """Render the sidebar with system controls and filters."""

    with st.sidebar:
        st.markdown("### 🚨 OPERATIONS PANEL")
        st.markdown("---")

        # System init button
        if not st.session_state.system_ready:
            if st.button("⚡ INITIALISE SYSTEM", type="primary", width="stretch"):
                try:
                    vs, llm, doc_count, chunk_count = load_rag_system()
                    st.session_state.vector_store = vs
                    st.session_state.llm = llm
                    st.session_state.doc_count = doc_count
                    st.session_state.chunk_count = chunk_count
                    st.session_state.system_ready = True
                    st.rerun()
                except Exception as e:
                    st.error(f"System initialisation failed:\n{e}")
                    logger.error(f"System init error: {e}")
        else:
            st.success("✅ SYSTEM ONLINE")
            col1, col2 = st.columns(2)
            col1.metric("Documents", st.session_state.doc_count)
            col2.metric("Chunks", st.session_state.chunk_count)

        st.markdown("---")
        st.markdown("**QUERY FILTERS**")
        st.caption("Restrict retrieval scope to relevant context")

        options = get_filter_options()

        location_filter = st.selectbox(
            "📍 Location",
            options=options["places"],
            index=None,
            placeholder="All locations (or type a place)",
            accept_new_options=True,
            help="Restrict retrieval to documents whose location contains this name "
                 "(e.g. 'Hunter' matches Newcastle, Hexham and Cessnock records).",
        )

        agency_filter = st.selectbox(
            "🏛️ Agency",
            options=["(All agencies)"] + options["agencies"],
            help="Filter by responsible agency.",
        )

        severity_filter = st.selectbox(
            "⚠️ Severity",
            options=["(All severities)", "extreme", "high", "medium", "low"],
            help="Filter by incident severity level.",
        )

        top_k = st.slider(
            "🔍 Documents to Retrieve",
            min_value=2,
            max_value=10,
            value=TOP_K_RESULTS,
            help="Number of documents retrieved per query. Higher = broader context.",
        )

        st.markdown("---")
        st.markdown("**QUERY MODE**")
        prompt_type = st.radio(
            "Analysis type",
            options=["situational_awareness", "risk_prediction", "agency_deployment"],
            format_func=lambda x: {
                "situational_awareness": "📡 Situational Awareness",
                "risk_prediction": "⚠️ Risk Prediction",
                "agency_deployment": "👥 Agency Deployment",
            }.get(x, x),
            help="Select the analysis framing applied to the query.",
        )

        st.markdown("---")
        st.markdown("**EXAMPLE QUERIES**")
        for i, q in enumerate(EXAMPLE_QUERIES):
            st.button(
                q,
                key=f"example_{i}",
                width="stretch",
                help="Click to use this query",
                on_click=use_example_query,
                args=(q,),
            )

        st.markdown("---")
        st.caption(
            "🔬 **Research Prototype v1.0**\n\n"
            f"Architecture: LangChain + {VECTOR_STORE_TYPE.title()}DB\n\n"
            f"LLM: {LLM_DISPLAY}\n\n"
            f"Embeddings: {EMBEDDING_MODEL}\n\n"
            "Domain: Australian Emergency Management\n\n"
            "_For demonstration purposes only._"
        )

    return {
        "location": location_filter.strip() if location_filter and location_filter.strip() else None,
        "agency": None if agency_filter == "(All agencies)" else agency_filter,
        "severity": None if severity_filter == "(All severities)" else severity_filter,
        "top_k": top_k,
        "prompt_type": prompt_type,
    }


# ──────────────────────────────────────────────────────────
# MAIN CONTENT
# ──────────────────────────────────────────────────────────

def render_header():
    """Render the application header banner."""
    st.markdown(f"""
    <div class="app-header">
        <p class="app-title">
            <span class="status-active"></span>
            {APP_TITLE}
        </p>
        <p class="app-subtitle">{APP_SUBTITLE}</p>
    </div>
    """, unsafe_allow_html=True)


def _safe_markdown(text: str) -> str:
    """Escape characters Streamlit markdown would misread ($ starts LaTeX)."""
    return text.replace("$", "\\$")


def render_results(result: dict, filters: dict):
    """Render the RAG pipeline results in the main content area."""

    # ── Metrics Row ────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("⏱ Latency", f"{result['latency_seconds']}s")
    col2.metric("📄 Sources Retrieved", len(result["retrieved_docs"]))
    col3.metric("🔍 Query Mode", {
        "situational_awareness": "Situational",
        "risk_prediction": "Risk",
        "agency_deployment": "Deployment",
    }.get(result["prompt_type"], result["prompt_type"]))
    col4.metric(
        "📍 Location Filter",
        filters.get("location") or "None",
    )

    st.markdown("---")

    # ── Generated Answer ───────────────────────────────────
    st.markdown("### 📡 OPERATIONAL RESPONSE")

    with st.container(border=True):
        st.markdown(_safe_markdown(result["answer"]))

    # ── Citations ──────────────────────────────────────────
    if result["sources"]:
        st.markdown("**📚 Source Citations**")
        chips_html = " ".join(
            f'<span class="source-chip">{html.escape(src)}</span>'
            for src in result["sources"]
        )
        st.markdown(chips_html, unsafe_allow_html=True)

    st.markdown("---")

    # ── Retrieved Context (expandable) ────────────────────
    with st.expander(
        f"📂 Retrieved Context ({len(result['retrieved_docs'])} documents)",
        expanded=False,
    ):
        for idx, doc in enumerate(result["retrieved_docs"], start=1):
            meta = doc.metadata
            severity = str(meta.get("severity", "unknown"))
            severity_class = f"severity-{severity}" if severity in ["extreme", "high", "medium", "low"] else ""

            st.markdown(f"""
**[{idx}] {meta.get('source_type', 'Document').replace('_', ' ').title()}**
| ID: `{meta.get('incident_id', 'N/A')}` | Location: `{meta.get('location', 'Unknown')}` | Agency: `{meta.get('agency', 'Unknown')}` | <span class="{severity_class}">Severity: {html.escape(severity.upper())}</span>
""", unsafe_allow_html=True)

            content = doc.page_content
            st.markdown(
                f'<div class="context-card">{html.escape(content[:800])}{"..." if len(content) > 800 else ""}</div>',
                unsafe_allow_html=True,
            )

    # ── Query History ──────────────────────────────────────
    if st.session_state.query_history:
        with st.expander("🕑 Query History", expanded=False):
            for h in reversed(st.session_state.query_history[-10:]):
                st.markdown(
                    f"`{h['time']}` — {h['query']} *(Latency: {h['latency']}s, Sources: {h['sources']})*"
                )


# ──────────────────────────────────────────────────────────
# MAIN APPLICATION ENTRY POINT
# ──────────────────────────────────────────────────────────

def main():
    """Main application function."""
    init_session_state()

    render_header()
    filters = render_sidebar()

    # ── Query Input Area ───────────────────────────────────
    st.markdown("### 🔎 OPERATIONAL QUERY")

    query = st.text_area(
        "Enter your situational awareness query:",
        key="query_text",
        height=100,
        placeholder=(
            "Examples:\n"
            "• What operational risks exist near Dubbo?\n"
            "• Summarise flood response activity in NSW.\n"
            "• List closed roads affecting responders.\n"
            "• Identify emerging hazards in the Hunter Valley."
        ),
        max_chars=MAX_QUERY_LENGTH,
    )

    col_submit, col_clear = st.columns([1, 5])

    with col_submit:
        submit = st.button(
            "🚀 SUBMIT QUERY",
            type="primary",
            width="stretch",
            disabled=not st.session_state.system_ready,
        )

    with col_clear:
        st.button("🗑 Clear", on_click=clear_query)

    # ── Warning if system not ready ────────────────────────
    if not st.session_state.system_ready:
        st.info(
            "👈 Click **INITIALISE SYSTEM** in the sidebar to load the RAG pipeline before querying."
        )

    # ── Execute Query ──────────────────────────────────────
    if submit and query.strip():
        if not st.session_state.system_ready:
            st.error("System not initialised. Click 'INITIALISE SYSTEM' in the sidebar first.")
            return

        progress = st.empty()
        live_answer = st.empty()
        live = {"answer": "", "reasoning_tokens": 0, "last_draw": 0.0, "t0": time.perf_counter()}

        def on_event(kind: str, text: str):
            """Show generation progress; redraw at most ~4 times a second."""
            if kind == "status":
                progress.info(f"🧠 {text}")
                return
            if kind == "reasoning":
                live["reasoning_tokens"] += 1
            else:
                live["answer"] += text
            now = time.perf_counter()
            if now - live["last_draw"] < 0.25:
                return
            live["last_draw"] = now
            elapsed = int(now - live["t0"])
            if live["answer"].strip():
                progress.info(f"✍️ Writing response… {elapsed}s")
                live_answer.markdown(_safe_markdown(strip_reasoning(live["answer"])))
            else:
                progress.info(
                    f"🧠 Model is reasoning over the retrieved documents… "
                    f"{live['reasoning_tokens']} reasoning tokens · {elapsed}s"
                )

        progress.info("🔍 Retrieving relevant documents…")
        try:
            result = run_rag_chain(
                query=query.strip(),
                vector_store=st.session_state.vector_store,
                llm=st.session_state.llm,
                location=filters.get("location"),
                agency=filters.get("agency"),
                severity=filters.get("severity"),
                top_k=filters.get("top_k", TOP_K_RESULTS),
                prompt_type=filters.get("prompt_type", "situational_awareness"),
                on_event=on_event,
            )

            st.session_state.last_result = result

            # Add to query history
            st.session_state.query_history.append({
                "time": time.strftime("%H:%M:%S"),
                "query": query.strip()[:60],
                "latency": result["latency_seconds"],
                "sources": len(result["retrieved_docs"]),
            })

            logger.info(
                f"Query completed: latency={result['latency_seconds']}s, "
                f"sources={len(result['retrieved_docs'])}"
            )

        except Exception as e:
            st.error(f"Query execution failed: {e}")
            logger.error(f"Query error: {e}", exc_info=True)
        finally:
            progress.empty()
            live_answer.empty()

    elif submit:
        st.warning("Enter a query first.")

    # ── Display Results ────────────────────────────────────
    if st.session_state.last_result:
        render_results(st.session_state.last_result, filters)

    # ── Footer ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<small>⚠️ **Research Prototype** — Output is AI-generated from synthetic data. "
        "Not for operational use in real emergency scenarios. "
        "Always verify information with official agency communications and incident command.</small>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
