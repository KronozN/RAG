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

import re

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

from config import (
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD,
    MMR_LAMBDA,
    VECTOR_STORE_TYPE,
    LOG_FILE,
    LOG_LEVEL,
)
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)

# Type alias for supported vector stores
VectorStore = Chroma | FAISS

INCIDENT_ID_PATTERN = re.compile(r"\bINC-\d{4}-\d{3}\b", re.IGNORECASE)


def extract_incident_ids(query: str) -> list[str]:
    """
    Incident IDs named in the query, e.g. "INC-2024-008".

    Dense embeddings do not match identifiers reliably (a bare ID query
    retrieved five chunks of other incidents), so a named ID is applied as
    an exact metadata filter instead.
    """
    return sorted({m.upper() for m in INCIDENT_ID_PATTERN.findall(query)})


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
    incident_ids = extract_incident_ids(query)
    logger.info(
        f"Retrieving docs | query='{query[:60]}...' | "
        f"location={location} | agency={agency} | severity={severity} | "
        f"incident_ids={incident_ids} | top_k={top_k}"
    )

    if VECTOR_STORE_TYPE == "chroma":
        return _retrieve_chroma(
            query, vector_store, top_k, location, agency, severity, source_type, incident_ids
        )
    else:
        return _retrieve_faiss(
            query, vector_store, top_k, location, agency, severity, source_type, incident_ids
        )


def _retrieve_chroma(
    query: str,
    vector_store: Chroma,
    top_k: int,
    location: str | None,
    agency: str | None,
    severity: str | None,
    source_type: str | None,
    incident_ids: list[str] | None = None,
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
    if incident_ids:
        where_clauses.append({"incident_id": {"$in": incident_ids}})

    where: dict | None = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    search_kwargs = {"filter": where} if where else {}
    results = _relevant_diverse_search(
        vector_store, query, top_k, search_kwargs, gate=not incident_ids
    )
    logger.info(f"ChromaDB returned {len(results)} documents.")
    return results


def _doc_key(doc: Document) -> tuple:
    return (doc.page_content, doc.metadata.get("incident_id"), doc.metadata.get("chunk_index"))


def _relevant_diverse_search(
    vector_store: Chroma | FAISS,
    query: str,
    top_k: int,
    search_kwargs: dict,
    gate: bool = True,
) -> list[Document]:
    """
    Two-step search shared by both backends:

    1. Relevance gate: score a candidate pool and drop chunks below
       SIMILARITY_THRESHOLD, so off-topic queries retrieve nothing instead of
       the least-bad matches (which the LLM would then try to answer from).
    2. Diversity: pick the final top_k with maximal marginal relevance, so
       one verbose source type (e.g. incident reports) cannot crowd out short
       but relevant ones (e.g. traffic closures).

    gate=False skips step 1: used when the query names an incident ID, which
    is itself the relevance signal (the filter already scopes the search).
    """
    fetch_k = max(top_k * 4, 20)

    scored = vector_store.similarity_search_with_relevance_scores(
        query, k=fetch_k, **search_kwargs
    )
    threshold = SIMILARITY_THRESHOLD if gate else float("-inf")
    ranked = [d for d, score in scored if score >= threshold]
    relevant = {_doc_key(d) for d in ranked}
    if not relevant:
        best = max((score for _, score in scored), default=0.0)
        logger.info(
            f"No chunk reached the relevance threshold {threshold} "
            f"(best score {best:.3f})."
        )
        return []

    diverse = vector_store.max_marginal_relevance_search(
        query, k=top_k, fetch_k=fetch_k, lambda_mult=MMR_LAMBDA, **search_kwargs
    )
    picked = [d for d in diverse if _doc_key(d) in relevant]
    # MMR can choose chunks that fall below the threshold; replace them with
    # the next most relevant chunks so the caller still gets top_k when possible.
    seen = {_doc_key(d) for d in picked}
    for d in ranked:
        if len(picked) >= top_k:
            break
        if _doc_key(d) not in seen:
            picked.append(d)
            seen.add(_doc_key(d))
    return picked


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
    incident_ids: list[str] | None = None,
) -> list[Document]:
    """
    FAISS retrieval with post-retrieval metadata filtering.

    FAISS has no native metadata index; LangChain applies the filter
    callable to an oversampled candidate set. Like the Chroma path, a filter
    that matches nothing returns no documents rather than unfiltered ones.
    """
    def matches(meta: dict) -> bool:
        if location and location.lower() not in str(meta.get("location", "")).lower():
            return False
        if agency and agency.lower() not in str(meta.get("agency", "")).lower():
            return False
        if severity and str(meta.get("severity", "")).lower() != severity.lower():
            return False
        if source_type and meta.get("source_type", "") != source_type:
            return False
        if incident_ids and meta.get("incident_id") not in incident_ids:
            return False
        return True

    has_filter = any((location, agency, severity, source_type, incident_ids))
    search_kwargs = {"filter": matches} if has_filter else {}
    results = _relevant_diverse_search(
        vector_store, query, top_k, search_kwargs, gate=not incident_ids
    )
    logger.info(f"FAISS returned {len(results)} documents.")
    return results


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
        if int(meta.get("total_chunks", 1) or 1) > 1:
            # Long documents are split; say which part so two chunks of the
            # same document do not look like duplicate citations.
            source_label += f" | part {int(meta.get('chunk_index', 0)) + 1}/{meta['total_chunks']}"
        citations.append(source_label)

        context_parts.append(
            f"--- Source {idx}: {source_label} ---\n{doc.page_content}\n"
        )

    return "\n".join(context_parts), citations
