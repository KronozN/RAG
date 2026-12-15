"""
rag/retriever.py — Retrieval logic with metadata filtering for emergency context.

Research Note:
    Metadata-filtered retrieval is a key architectural pattern for
    domain-constrained RAG systems (Shi et al., 2023). In emergency
    management, restricting retrieval scope to the relevant location
    and agency prevents cross-incident context contamination — a
    failure mode analogous to the 'bystander effect' in information
    overload situations (Mileti & Sorensen, 1990).

    Top-K selection trades recall for precision. For emergency queries
    where precision is critical (e.g., road closures), lower K (3-5)
    is preferred. For broader situational summaries, higher K (7-10)
    improves coverage.

    Future Extension:
        - Hybrid retrieval: BM25 (sparse) + dense vector (ensemble retriever)
        - Cross-encoder reranking for precision improvement
        - Multi-vector ColBERT retrieval for long documents
        - Temporal recency weighting (more recent reports ranked higher)
        - Geospatial proximity filtering via PostGIS or GeoJSON bounding box
"""

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

from config import TOP_K_RESULTS, VECTOR_STORE_TYPE, LOG_FILE, LOG_LEVEL
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)

# Type alias for supported vector stores
VectorStore = Chroma | FAISS


def retrieve(
    query: str,
    vector_store: VectorStore,
    top_k: int = TOP_K_RESULTS,
    location: str | None = None,
    agency: str | None = None,
    severity: str | None = None,
    source_type: str | None = None,
) -> list[Document]:
    """
    Retrieve top-K relevant documents using similarity search with optional
    metadata filtering.

    ChromaDB supports native metadata filtering via `where` clauses.
    FAISS does not natively support metadata filtering, so post-retrieval
    filtering is applied for FAISS backends (with a larger initial K).

    Args:
        query: Natural language query from the incident commander or responder.
        vector_store: Initialised ChromaDB or FAISS vector store.
        top_k: Number of documents to retrieve.
        location: Filter by location/region string (partial match).
        agency: Filter by agency name (partial match).
        severity: Filter by severity level (exact match).
        source_type: Filter by document type (incident_report, weather_bulletin, etc.)

    Returns:
        List of relevant Document objects ordered by similarity.

    Example:
        >>> docs = retrieve(
        ...     query="What are the flood risks near Windsor?",
        ...     vector_store=store,
        ...     location="Windsor",
        ...     agency="NSW SES"
        ... )
    """
    logger.info(
        f"Retrieving docs | query='{query[:60]}...' | "
        f"location={location} | agency={agency} | severity={severity} | top_k={top_k}"
    )

    if VECTOR_STORE_TYPE == "chroma":
        return _retrieve_chroma(
            query, vector_store, top_k, location, agency, severity, source_type
        )
    else:
        return _retrieve_faiss(
            query, vector_store, top_k, location, agency, severity, source_type
        )


def _retrieve_chroma(
    query: str,
    vector_store: Chroma,
    top_k: int,
    location: str | None,
    agency: str | None,
    severity: str | None,
    source_type: str | None,
) -> list[Document]:
    """
    ChromaDB-native metadata-filtered similarity search.

    Location and agency use case-insensitive substring matching
    (e.g. "Dubbo" matches "Central West NSW - Dubbo and Surrounds").
    ChromaDB's metadata `where` clause has no substring operator (its
    `$contains` applies to array values and silently matched nothing), so
    we resolve the substring against the stored values first and filter
    natively with `$in`.
    """

    where_clauses: list[dict] = []

    for field, needle in (("location", location), ("agency", agency)):
        if needle:
            matches = _matching_metadata_values(vector_store, field, needle)
            if not matches:
                logger.info(f"No stored {field} contains '{needle}'.")
                return []
            where_clauses.append({field: {"$in": matches}})
    if severity:
        where_clauses.append({"severity": {"$eq": severity.lower()}})
    if source_type:
        where_clauses.append({"source_type": {"$eq": source_type}})

    where: dict | None = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    try:
        if where:
            results = vector_store.similarity_search(query, k=top_k, filter=where)
        else:
            results = vector_store.similarity_search(query, k=top_k)

        logger.info(f"ChromaDB returned {len(results)} documents.")
        return results

    except Exception as e:
        logger.error(f"ChromaDB retrieval error: {e}")
        # Fallback: unfiltered search
        logger.warning("Falling back to unfiltered search.")
        try:
            return vector_store.similarity_search(query, k=top_k)
        except Exception as fallback_err:
            logger.error(f"Fallback retrieval also failed: {fallback_err}")
            return []



def _matching_metadata_values(vector_store: Chroma, field: str, needle: str) -> list[str]:
    """Return the distinct stored values of `field` containing `needle` (case-insensitive)."""
    metadatas = vector_store.get(include=["metadatas"])["metadatas"]
    values = {str(m.get(field)) for m in metadatas if m.get(field) is not None}
    return sorted(v for v in values if needle.lower() in v.lower())

def _retrieve_faiss(
    query: str,
    vector_store: FAISS,
    top_k: int,
    location: str | None,
    agency: str | None,
    severity: str | None,
    source_type: str | None,
) -> list[Document]:
    """
    FAISS retrieval with post-retrieval metadata filtering.

    FAISS does not support native metadata filtering. We retrieve a
    larger candidate set (top_k * 4) and filter post-hoc by metadata.
    """
    candidate_k = top_k * 4  # Oversample to compensate for filter reduction

    try:
        candidates = vector_store.similarity_search(query, k=candidate_k)
    except Exception as e:
        logger.error(f"FAISS retrieval error: {e}")
        return []

    # Apply metadata filters
    filtered = []
    for doc in candidates:
        meta = doc.metadata

        if location and location.lower() not in meta.get("location", "").lower():
            continue
        if agency and agency.lower() not in meta.get("agency", "").lower():
            continue
        if severity and meta.get("severity", "").lower() != severity.lower():
            continue
        if source_type and meta.get("source_type", "") != source_type:
            continue

        filtered.append(doc)

        if len(filtered) >= top_k:
            break

    # If filters eliminated all results, return unfiltered top-K
    if not filtered:
        logger.warning("Metadata filters returned 0 results. Returning unfiltered top-K.")
        filtered = candidates[:top_k]

    logger.info(f"FAISS returned {len(filtered)} documents after filtering.")
    return filtered


def format_retrieved_context(documents: list[Document]) -> tuple[str, list[str]]:
    """
    Format retrieved documents into a single context string and citation list.

    Returns:
        Tuple of (context_string, source_citations).
        context_string: Concatenated document content for LLM injection.
        source_citations: List of human-readable source identifiers.
    """
    if not documents:
        return "No relevant documents retrieved.", []

    context_parts: list[str] = []
    citations: list[str] = []

    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata
        source_id = meta.get("incident_id", "N/A")
        source_type = meta.get("source_type", "unknown").replace("_", " ").title()
        location = meta.get("location", "Unknown Location")
        timestamp = meta.get("timestamp", "Unknown Time")

        source_label = f"[{idx}] {source_type} | {source_id} | {location} | {timestamp}"
        citations.append(source_label)

        context_parts.append(
            f"--- Source {idx}: {source_label} ---\n{doc.page_content}\n"
        )

    return "\n".join(context_parts), citations
