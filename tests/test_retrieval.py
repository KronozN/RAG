"""Retrieval quality and metadata filters against the real dataset."""

import pytest

from rag.retriever import retrieve, format_retrieved_context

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


@pytest.mark.parametrize("query", EXAMPLE_QUERIES)
def test_example_queries_retrieve_full_context(vector_store, query):
    docs = retrieve(query, vector_store, top_k=5)
    assert len(docs) == 5


@pytest.mark.parametrize("query", [
    "cat is running behind the mouse with a knife",
    "recipe for chocolate cake",
    # Scored 0.30-0.41: passed the old 0.3 threshold
    "What is the capital of France?",
    "How tall is Mount Everest?",
    "Explain quantum computing",
])
def test_off_topic_queries_retrieve_nothing(vector_store, query):
    assert retrieve(query, vector_store) == []


@pytest.mark.parametrize("query, key", [
    ("What evacuation zones are currently active?", "evacuation_zones"),
    ("List closed roads affecting responders.", "road_closures"),
    ("Provide agency deployment status.", "deployment"),
])
def test_list_questions_retrieve_the_complete_rollup_first(vector_store, query, key):
    docs = retrieve(query, vector_store, top_k=5)
    assert docs[0].metadata.get("summary_key") == key


def test_specific_questions_still_lead_with_specific_records(vector_store):
    docs = retrieve("What operational risks exist near Dubbo?", vector_store, top_k=5)
    assert docs[0].metadata["source_type"] != "operational_summary"


def test_filters_exclude_rollups(vector_store):
    docs = retrieve("evacuation zones", vector_store, location="Dubbo", top_k=10)
    assert docs and all(d.metadata["source_type"] != "operational_summary" for d in docs)


def test_road_closure_query_includes_traffic_records(vector_store):
    docs = retrieve("List closed roads affecting responders.", vector_store, top_k=5)
    assert "traffic_status" in {d.metadata["source_type"] for d in docs}


def test_location_filter_is_substring_and_case_insensitive(vector_store):
    docs = retrieve("flood and road status", vector_store, location="dubbo")
    assert docs
    assert all("dubbo" in d.metadata["location"].lower() for d in docs)


def test_region_filter_reaches_traffic_and_field_logs(vector_store):
    docs = retrieve("road closures and unit deployment", vector_store,
                    location="Hunter", top_k=10)
    types = {d.metadata["source_type"] for d in docs}
    assert {"traffic_status", "responder_log"} <= types


def test_unknown_location_returns_nothing(vector_store):
    assert retrieve("storm damage", vector_store, location="Beverly Hills") == []


def test_agency_filter(vector_store):
    docs = retrieve("road closures", vector_store, agency="Transport for NSW")
    assert docs and all(d.metadata["agency"] == "Transport for NSW" for d in docs)


def test_severity_filter_covers_all_source_types(vector_store):
    docs = retrieve("current situation", vector_store, severity="extreme", top_k=10)
    assert docs and all(d.metadata["severity"] == "extreme" for d in docs)
    assert len({d.metadata["source_type"] for d in docs}) > 1


def test_combined_filters(vector_store):
    docs = retrieve("fire", vector_store, location="Katoomba", severity="extreme")
    assert docs
    for d in docs:
        assert "katoomba" in d.metadata["location"].lower()
        assert d.metadata["severity"] == "extreme"


def test_format_context_numbers_sources(vector_store):
    docs = retrieve("bushfire evacuation", vector_store, top_k=3)
    context, citations = format_retrieved_context(docs)
    assert len(citations) == 3
    for i in (1, 2, 3):
        assert f"--- Source {i}:" in context


def test_region_filter_reaches_incident_reports(vector_store):
    docs = retrieve("Provide agency deployment status in the Hunter Valley.", vector_store,
                    location="Hunter", top_k=10)
    incidents = {d.metadata["incident_id"] for d in docs
                 if d.metadata["source_type"] == "incident_report"}
    assert incidents & {"INC-2024-003", "INC-2024-007", "INC-2024-008", "INC-2024-013"}


@pytest.mark.parametrize("query", ["INC-2024-008", "What roads are closed for inc-2024-008?"])
def test_incident_id_in_query_is_matched_exactly(vector_store, query):
    docs = retrieve(query, vector_store, top_k=5)
    assert docs
    assert {d.metadata["incident_id"] for d in docs} == {"INC-2024-008"}
    assert "incident_report" in {d.metadata["source_type"] for d in docs}


def test_unknown_incident_id_returns_nothing(vector_store):
    assert retrieve("INC-2024-099", vector_store) == []


def test_specific_place_question_stays_on_topic(vector_store):
    """At MMR lambda 0.5 a Kosciuszko log displaced the Dubbo incident report."""
    docs = retrieve("What is happening at Dubbo?", vector_store, top_k=5)
    assert all("dubbo" in d.page_content.lower() for d in docs)
    assert ("incident_report", "INC-2024-004") in {
        (d.metadata["source_type"], d.metadata["incident_id"]) for d in docs
    }
