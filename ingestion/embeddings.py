"""
ingestion/embeddings.py — Embedding generation and vector store management.

Research Note:
    Dense retrieval via bi-encoder embeddings (Karpukhin et al., 2020)
    is the dominant paradigm for open-domain RAG. BGE-small-en-v1.5
    provides strong performance at low compute cost, suitable for
    edge deployment in remote incident command posts with limited
    connectivity — a realistic operational constraint for Australian
    emergency services in regional and remote areas.

    Persistence of the vector store avoids recomputation overhead
    during live incident response, where latency directly impacts
    situational awareness quality (Endsley, 1995).

    Future Extension:
        - Hybrid retrieval: sparse BM25 + dense embeddings (ensemble)
        - Real-time vector index updates for live data streams
        - Multi-vector retrieval (ColBERT-style) for fine-grained matching
        - GPU acceleration via CUDA for high-volume ingestion at state EOC level
"""

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    VECTOR_STORE_TYPE,
    CHROMA_PERSIST_DIR,
    FAISS_INDEX_PATH,
    LOG_FILE,
    LOG_LEVEL,
)
from utils.logging import get_logger

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)

FINGERPRINT_FILE = "index_fingerprint.txt"


def _fingerprint(documents: list[Document]) -> str:
    """
    Hash of the chunk texts, their metadata and the embedding model.

    Stored next to the persisted index: when the data, chunking settings or
    embedding model change, the fingerprint no longer matches and the index
    is rebuilt instead of silently serving stale vectors.
    """
    h = hashlib.sha256(EMBEDDING_MODEL.encode())
    for doc in _sanitise_metadata(documents):
        h.update(doc.page_content.encode())
        h.update(json.dumps(doc.metadata, sort_keys=True).encode())
    return h.hexdigest()


def _index_is_current(index_dir: Path, fingerprint: str) -> bool:
    marker = index_dir / FINGERPRINT_FILE
    return marker.exists() and marker.read_text().strip() == fingerprint


def _write_fingerprint(index_dir: Path, fingerprint: str) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / FINGERPRINT_FILE).write_text(fingerprint)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialise the sentence-transformer embedding model.

    Returns:
        HuggingFaceEmbeddings instance ready for document and query encoding.
    """
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL} on {EMBEDDING_DEVICE}")

    embed_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},  # Cosine similarity normalisation
    )

    logger.info("Embedding model loaded successfully.")
    return embed_model


def build_vector_store(
    documents: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    force_rebuild: bool = False,
) -> Chroma | FAISS:
    """
    Build or reload a persistent vector store from chunked documents.

    Checks for existing persisted index and reloads without recomputation
    unless force_rebuild=True. This is critical for operational continuity —
    emergency systems cannot afford multi-minute reindex delays during
    active incidents.

    Args:
        documents: List of chunked Document objects.
        embedding_model: Initialised embedding model instance.
        force_rebuild: If True, overwrite existing index.

    Returns:
        Populated vector store instance (Chroma or FAISS).

    Raises:
        ValueError: If VECTOR_STORE_TYPE is not recognised.
        RuntimeError: If vector store construction fails.
    """
    if VECTOR_STORE_TYPE == "chroma":
        return _build_chroma(documents, embedding_model, force_rebuild)
    elif VECTOR_STORE_TYPE == "faiss":
        return _build_faiss(documents, embedding_model, force_rebuild)
    else:
        raise ValueError(
            f"Unknown VECTOR_STORE_TYPE: '{VECTOR_STORE_TYPE}'. "
            "Supported values: 'chroma', 'faiss'."
        )


def _build_chroma(
    documents: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    force_rebuild: bool,
) -> Chroma:
    """Build or reload a ChromaDB vector store."""

    persist_path = Path(CHROMA_PERSIST_DIR)
    fingerprint = _fingerprint(documents)

    if persist_path.exists() and not force_rebuild and _index_is_current(persist_path, fingerprint):
        logger.info(f"Loading existing ChromaDB index from {CHROMA_PERSIST_DIR}")
        try:
            vector_store = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embedding_model,
                collection_name="responder_rag",
            )
            count = vector_store._collection.count()
            if count == len(documents):
                logger.info(f"ChromaDB loaded: {count} vectors in index.")
                return vector_store
            logger.warning(
                f"ChromaDB holds {count} vectors but {len(documents)} chunks expected. Rebuilding."
            )
        except Exception as e:
            logger.warning(f"Could not load existing ChromaDB: {e}. Rebuilding.")
    elif persist_path.exists():
        logger.info("Source data or settings changed since the index was built. Rebuilding.")

    # Start from an empty collection: Chroma.from_documents() appends to an
    # existing one, which would duplicate every chunk.
    if persist_path.exists():
        try:
            Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embedding_model,
                collection_name="responder_rag",
            ).delete_collection()
        except Exception as e:
            logger.warning(f"Could not clear old ChromaDB collection: {e}")

    logger.info(f"Building new ChromaDB index with {len(documents)} chunks...")
    try:
        # Sanitise metadata — ChromaDB requires all values to be str, int, float, or bool
        sanitised_docs = _sanitise_metadata(documents)

        vector_store = Chroma.from_documents(
            documents=sanitised_docs,
            embedding=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name="responder_rag",
        )
        _write_fingerprint(persist_path, fingerprint)
        logger.info("ChromaDB index built and persisted successfully.")
        return vector_store

    except Exception as e:
        logger.error(f"ChromaDB build failed: {e}")
        raise RuntimeError(f"ChromaDB construction error: {e}") from e


def _build_faiss(
    documents: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    force_rebuild: bool,
) -> FAISS:
    """Build or reload a FAISS vector store."""

    faiss_path = Path(FAISS_INDEX_PATH)
    fingerprint = _fingerprint(documents)

    if faiss_path.exists() and not force_rebuild and _index_is_current(faiss_path, fingerprint):
        logger.info(f"Loading existing FAISS index from {FAISS_INDEX_PATH}")
        try:
            vector_store = FAISS.load_local(
                FAISS_INDEX_PATH,
                embedding_model,
                allow_dangerous_deserialization=True,
            )
            logger.info("FAISS index loaded successfully.")
            return vector_store
        except Exception as e:
            logger.warning(f"Could not load FAISS index: {e}. Rebuilding.")

    logger.info(f"Building new FAISS index with {len(documents)} chunks...")
    try:
        sanitised_docs = _sanitise_metadata(documents)
        vector_store = FAISS.from_documents(sanitised_docs, embedding_model)
        vector_store.save_local(FAISS_INDEX_PATH)
        _write_fingerprint(faiss_path, fingerprint)
        logger.info("FAISS index built and saved successfully.")
        return vector_store

    except Exception as e:
        logger.error(f"FAISS build failed: {e}")
        raise RuntimeError(f"FAISS construction error: {e}") from e


def _sanitise_metadata(documents: list[Document]) -> list[Document]:
    """
    Ensure all metadata values are ChromaDB-compatible types.
    Converts non-primitive types (list, dict, None) to strings.

    Args:
        documents: Documents with arbitrary metadata values.

    Returns:
        Documents with sanitised metadata.
    """
    sanitised = []
    for doc in documents:
        clean_meta: dict = {}
        for key, value in doc.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean_meta[key] = value
            elif value is None:
                clean_meta[key] = ""
            else:
                clean_meta[key] = str(value)
        sanitised.append(Document(page_content=doc.page_content, metadata=clean_meta))
    return sanitised
