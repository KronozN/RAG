"""
ingestion/chunking.py — Document chunking strategies for emergency RAG.

Research Note:
    Chunk size selection is a critical hyperparameter in RAG systems.
    Emergency reports require sufficient context window to preserve
    operational coherence (e.g., a flood rescue account must not be
    split mid-rescue). Overlap ensures key transitions are not lost at
    chunk boundaries (Gao et al., 2023; Chen et al., 2024).

    For situational awareness applications, the recommendation from
    Endsley & Jones (2012) to maintain 'global picture' awareness
    maps directly to preserving longer context chunks for high-level
    queries, while short chunks serve precision retrieval for
    specific data fields (road closure status, agency deployment).

    Empirical guidance:
    - Chunk size 512–1024 tokens: best for paragraph-level semantic retrieval
    - Overlap 10–20% of chunk size: prevents boundary artefacts
    - Separator priority: double newlines, then single newlines
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP
from utils.logging import get_logger
from config import LOG_FILE, LOG_LEVEL

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents into overlapping chunks using recursive character splitting.

    Preserves all original metadata across chunks. Each chunk inherits the
    parent document's metadata, with an added 'chunk_index' field for
    source traceability in citations.

    Args:
        documents: List of LangChain Document objects to chunk.

    Returns:
        List of chunked Document objects with preserved metadata.

    Design Note:
        RecursiveCharacterTextSplitter is preferred over fixed-size splitting
        because it respects natural language boundaries (paragraphs, sentences),
        which maintains semantic coherence in emergency report text.

    Future Extension:
        - Semantic chunking using embedding similarity between sentences
        - Document-type-aware chunking (e.g., shorter chunks for CSV rows)
        - Sliding window chunking for streaming data ingestion
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunked_documents: list[Document] = []
    total_input = len(documents)

    for doc_idx, doc in enumerate(documents):
        if doc.metadata.get("source_type") == "operational_summary":
            # Roll-ups are only useful whole: splitting one would bring back
            # the partial-list problem they exist to solve.
            chunks = [Document(page_content=doc.page_content, metadata=dict(doc.metadata))]
        else:
            chunks = splitter.split_documents([doc])

        # Continuation chunks lose the document's header (title, ID,
        # location). Repeat it so a chunk holding e.g. only the
        # "Evacuation Zones:" line still says which incident it belongs to.
        header = _context_header(doc)
        for chunk_idx, chunk in enumerate(chunks):
            if chunk_idx > 0 and header:
                chunk.page_content = f"{header}\n{chunk.page_content}"

        # Enrich each chunk with index and parent reference
        for chunk_idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = chunk_idx
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.metadata["parent_doc_index"] = doc_idx
            chunked_documents.append(chunk)

    logger.info(
        f"Chunked {total_input} documents into {len(chunked_documents)} chunks "
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )

    return chunked_documents


def _context_header(doc: Document) -> str:
    """One-line header identifying the parent document of a chunk."""
    lines = doc.page_content.splitlines()
    title = lines[0].strip() if lines else ""
    meta = doc.metadata
    details = " | ".join(
        str(meta[k]) for k in ("incident_id", "location", "timestamp") if meta.get(k)
    )
    if not title and not details:
        return ""
    return f"[Continued] {title} ({details})"
