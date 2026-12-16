"""
rag/chains.py — LangChain RAG chain construction and execution.

Research Note:
    The RAG chain architecture implements the retrieve-then-read paradigm
    (Lewis et al., 2020). The chain decouples retrieval from generation,
    enabling independent evaluation and improvement of each component —
    critical for responsible AI deployment in emergency contexts where
    each failure mode (retrieval miss vs. hallucination) requires distinct
    mitigations (Gao et al., 2023).

    Grounded generation with explicit citation requirements is enforced
    at the prompt level (see rag/prompts.py), addressing the reliability
    concerns identified in emergency AI literature (Chen et al., 2024;
    Shen et al., 2023).

    Latency considerations:
    - Embedding query: ~50ms (CPU)
    - Vector search: ~20ms (ChromaDB, 1K vectors)
    - LLM generation: seconds for instruct models; one to several minutes
      for local thinking models, which reason before answering
    - Output is streamed (on_event callback) so the UI shows live progress

    Future Extension:
        - Async chain execution for Streamlit streaming
        - Multi-hop retrieval for complex multi-incident queries
        - Conversational memory for sustained incident briefing sessions
        - Retrieval-augmented fact-checking post-generation
"""

import time
from typing import Any, Callable

from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM
from langchain_core.prompts import PromptTemplate

from rag.retriever import retrieve, format_retrieved_context, extract_incident_ids
from rag.prompts import get_prompt
from models.llm import strip_reasoning, stream_events
from config import TOP_K_RESULTS, LOG_FILE, LOG_LEVEL
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)


def run_rag_chain(
    query: str,
    vector_store: Any,
    llm: BaseLLM,
    location: str | None = None,
    agency: str | None = None,
    severity: str | None = None,
    top_k: int = TOP_K_RESULTS,
    prompt_type: str = "situational_awareness",
    on_event: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """
    Execute the full RAG pipeline: retrieve → format → generate.

    Args:
        query: Natural language query from the user.
        vector_store: Initialised vector store (Chroma or FAISS).
        llm: Initialised LangChain-compatible LLM instance.
        location: Optional location filter for retrieval.
        agency: Optional agency filter for retrieval.
        severity: Optional severity filter for retrieval.
        top_k: Number of documents to retrieve.
        prompt_type: Prompt template to use (see rag/prompts.py).
        on_event: Optional callback receiving ("status" | "reasoning" | "answer",
            text) pieces as the model works, for live progress in the UI.

    Returns:
        Dict containing:
            - answer: Generated response text
            - sources: List of source citation strings
            - retrieved_docs: Raw retrieved documents
            - context: Formatted context string injected into prompt
            - latency_seconds: Total pipeline latency
            - prompt_type: Prompt template used
    """
    start_time = time.perf_counter()

    # ── STEP 1: Retrieval ──────────────────────────────────
    logger.info(f"RAG chain started | query='{query[:60]}...' | prompt_type={prompt_type}")

    retrieved_docs: list[Document] = retrieve(
        query=query,
        vector_store=vector_store,
        top_k=top_k,
        location=location,
        agency=agency,
        severity=severity,
    )

    if not retrieved_docs:
        logger.warning("No documents retrieved. Returning no-context response.")
        active = [
            f"{name} = '{value}'"
            for name, value in (("location", location), ("agency", agency), ("severity", severity))
            if value
        ]
        incident_ids = extract_incident_ids(query)
        if incident_ids:
            message = (
                f"No documents found for incident {', '.join(incident_ids)}"
                + (" with the selected filters (" + ", ".join(active) + ")" if active else "")
                + ". Check the incident ID"
                + (" or remove a filter." if active else ".")
            )
        elif active:
            message = (
                "No documents match the selected filters ("
                + ", ".join(active)
                + "). Try removing or changing a filter."
            )
        else:
            message = (
                "No documents in the operational dataset are relevant to this query. "
                "The system only answers from the indexed incident reports, weather "
                "bulletins, traffic status and responder logs. Try rephrasing the "
                "query around an incident, location, hazard or agency."
            )
        return {
            "answer": message,
            "sources": [],
            "retrieved_docs": [],
            "context": "",
            "latency_seconds": round(time.perf_counter() - start_time, 2),
            "prompt_type": prompt_type,
        }

    # ── STEP 2: Context Formatting ─────────────────────────
    context_str, citations = format_retrieved_context(retrieved_docs)

    # ── STEP 3: Prompt Construction ────────────────────────
    prompt_template: PromptTemplate = get_prompt(prompt_type)
    filled_prompt: str = prompt_template.format(
        context=context_str,
        query=query,
    )

    logger.info(
        f"Context prepared: {len(retrieved_docs)} docs, "
        f"{len(context_str)} chars injected into prompt."
    )

    # ── STEP 4: LLM Generation ────────────────────────────
    try:
        logger.info("Sending prompt to LLM for generation...")
        if on_event:
            # Prompt processing can take tens of seconds before the first token
            on_event("status", f"Model is reading {len(retrieved_docs)} retrieved documents…")
        answer_parts: list[str] = []
        reasoned = False
        for kind, text in stream_events(llm, filled_prompt):
            if kind == "answer":
                answer_parts.append(text)
            else:
                reasoned = True
            if on_event:
                on_event(kind, text)

        # Thinking models (Qwen3 etc.) may also put reasoning inline
        answer = strip_reasoning("".join(answer_parts))
        if not answer:
            answer = (
                "[The model used its whole token budget reasoning and produced no answer. "
                "Increase LLM_MAX_TOKENS in .env or retry the query.]"
                if reasoned
                else "[The language model returned an empty response. Please retry the query.]"
            )

    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        answer = (
            f"[LLM Generation Error] The language model failed to generate a response. "
            f"Retrieved {len(retrieved_docs)} documents. Error: {str(e)[:200]}\n\n"
            f"Retrieved context is available below for manual review."
        )

    latency = round(time.perf_counter() - start_time, 2)
    logger.info(f"RAG chain completed in {latency}s")

    return {
        "answer": answer,
        "sources": citations,
        "retrieved_docs": retrieved_docs,
        "context": context_str,
        "latency_seconds": latency,
        "prompt_type": prompt_type,
    }
