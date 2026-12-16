"""
Shared fixtures. Tests never call a real LLM server: they use FakeLLM, and
the vector index is built in a temporary directory so the app's own index
under vector_store/ is never touched.
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Test the shipped, calibrated retrieval settings rather than whatever a local
# .env sets (load_dotenv never overrides variables that are already set).
os.environ["SIMILARITY_THRESHOLD"] = "0.42"
os.environ["MMR_LAMBDA"] = "0.7"


class FakeLLM:
    """Stands in for any provider: records prompts, streams a fixed reply."""

    def __init__(self, reply: str = "**OPERATIONAL SUMMARY:**\nAll clear [Source 1].",
                 reasoning: str = "", fail: bool = False):
        self.reply = reply
        self.reasoning = reasoning
        self.fail = fail
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("server unreachable")
        return self.reply

    def stream_events(self, prompt: str):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("server unreachable")
        for word in self.reasoning.split():
            yield "reasoning", word + " "
        for word in self.reply.split(" "):
            yield "answer", word + " "


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture(scope="session")
def documents():
    from ingestion.loader import load_all_documents
    return load_all_documents()


@pytest.fixture(scope="session")
def chunks(documents):
    from ingestion.chunking import chunk_documents
    return chunk_documents(documents)


@pytest.fixture(scope="session")
def embedding_model():
    from ingestion.embeddings import get_embedding_model
    return get_embedding_model()


@pytest.fixture(scope="session")
def vector_store(chunks, embedding_model, tmp_path_factory):
    """A Chroma index built from the real data, in a temporary directory."""
    import ingestion.embeddings as emb

    mp = pytest.MonkeyPatch()
    mp.setattr(emb, "CHROMA_PERSIST_DIR", str(tmp_path_factory.mktemp("chroma")))
    try:
        yield emb.build_vector_store(chunks, embedding_model)
    finally:
        mp.undo()
