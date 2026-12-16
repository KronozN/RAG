"""LLM output handling and the end-to-end RAG chain (with a fake LLM)."""

import pytest

from conftest import FakeLLM
from models.llm import strip_reasoning, stream_events
from rag.chains import run_rag_chain
from rag.prompts import PROMPT_MAP


# ── Reasoning removal ─────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("plain answer", "plain answer"),
    ("<think>weighing sources</think>\n\nAnswer", "Answer"),
    ("reasoning without opening tag</think>\nAnswer", "Answer"),
    ("", ""),
])
def test_strip_reasoning(raw, expected):
    assert strip_reasoning(raw) == expected


def test_strip_reasoning_flags_truncated_thought():
    assert "ran out of tokens" in strip_reasoning("<think>never finishes")


class InlineStreamingLLM:
    """A LangChain-style LLM whose stream() puts <think> tags inline,
    split awkwardly across chunks."""

    def __init__(self, pieces):
        self.pieces = pieces

    def stream(self, prompt):
        yield from self.pieces


def test_stream_events_splits_inline_think_tags_across_chunks():
    llm = InlineStreamingLLM(["<thi", "nk>plan ", "the reply</th", "ink>Final ", "answer"])
    events = list(stream_events(llm, "q"))
    reasoning = "".join(t for k, t in events if k == "reasoning")
    answer = "".join(t for k, t in events if k == "answer")
    assert reasoning == "plan the reply"
    assert answer == "Final answer"


def test_stream_events_plain_model():
    events = list(stream_events(InlineStreamingLLM(["Hello ", "world"]), "q"))
    assert "".join(t for _, t in events) == "Hello world"
    assert {k for k, _ in events} == {"answer"}


# ── RAG chain ─────────────────────────────────────────────

@pytest.mark.parametrize("prompt_type", sorted(PROMPT_MAP))
def test_chain_runs_every_prompt_mode(vector_store, prompt_type):
    llm = FakeLLM()
    result = run_rag_chain("List closed roads affecting responders.", vector_store, llm,
                           prompt_type=prompt_type)
    assert result["answer"] == llm.reply
    assert len(result["sources"]) == len(result["retrieved_docs"]) > 0
    assert result["prompt_type"] == prompt_type
    # The retrieved context and the query reach the model
    assert "--- Source 1:" in llm.prompts[0]
    assert "List closed roads affecting responders." in llm.prompts[0]


def test_chain_streams_progress_and_hides_reasoning(vector_store):
    llm = FakeLLM(reply="Roads closed [Source 1].", reasoning="let me check the sources")
    events = []
    result = run_rag_chain("road closures", vector_store, llm,
                           on_event=lambda k, t: events.append(k))
    assert events[0] == "status"
    assert "reasoning" in events and "answer" in events
    assert result["answer"] == "Roads closed [Source 1]."


def test_chain_reports_token_budget_exhausted(vector_store):
    llm = FakeLLM(reply="", reasoning="thinking forever")
    result = run_rag_chain("road closures", vector_store, llm)
    assert "LLM_MAX_TOKENS" in result["answer"]


def test_chain_no_documents_explains_filters(vector_store):
    llm = FakeLLM()
    result = run_rag_chain("storm", vector_store, llm, location="Beverly Hills")
    assert "location = 'Beverly Hills'" in result["answer"]
    assert result["sources"] == [] and not llm.prompts  # LLM never called


def test_chain_off_topic_query_skips_llm(vector_store):
    llm = FakeLLM()
    result = run_rag_chain("recipe for chocolate cake", vector_store, llm)
    assert "No documents in the operational dataset" in result["answer"]
    assert not llm.prompts


def test_chain_survives_llm_failure(vector_store):
    result = run_rag_chain("road closures", vector_store, FakeLLM(fail=True))
    assert result["answer"].startswith("[LLM Generation Error]")
    assert result["retrieved_docs"]  # context still shown for manual review


def test_chain_unknown_incident_id_says_so(vector_store):
    llm = FakeLLM()
    result = run_rag_chain("What is the status of INC-2024-099?", vector_store, llm)
    assert "No documents found for incident INC-2024-099" in result["answer"]
    assert not llm.prompts
