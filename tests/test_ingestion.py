"""Loading, metadata normalisation, chunking and index persistence."""

from collections import Counter

from config import CHUNK_SIZE
from ingestion.loader import SEVERITY_LEVELS, _join_location


def test_all_sources_load(documents):
    counts = Counter(d.metadata["source_type"] for d in documents)
    assert counts == {
        "incident_report": 15,
        "weather_bulletin": 10,
        "responder_log": 10,
        "traffic_status": 23,
        "operational_summary": 4,
    }


def test_every_document_uses_the_shared_severity_scale(documents):
    """The UI severity filter must mean the same thing for every source."""
    bad = {(d.metadata["source_type"], d.metadata["severity"])
           for d in documents
           if d.metadata["source_type"] != "operational_summary"
           and d.metadata["severity"] not in SEVERITY_LEVELS}
    assert not bad


def test_responder_logs_inherit_incident_severity(documents):
    incident = {d.metadata["incident_id"]: d.metadata["severity"]
                for d in documents if d.metadata["source_type"] == "incident_report"}
    for d in documents:
        if d.metadata["source_type"] == "responder_log":
            assert d.metadata["severity"] == incident[d.metadata["incident_id"]]


def test_traffic_keeps_closure_status_and_maps_severity(documents):
    expected = {"closed": "high", "partial": "medium", "open": "low"}
    traffic = [d for d in documents if d.metadata["source_type"] == "traffic_status"]
    for d in traffic:
        assert d.metadata["severity"] == expected[d.metadata["closure_status"]]


def test_traffic_location_includes_affected_town(documents):
    locations = {d.metadata["location"] for d in documents
                 if d.metadata["source_type"] == "traffic_status"}
    assert "Central West - Dubbo" in locations


def test_join_location():
    assert _join_location("Hunter", "Hexham") == "Hunter - Hexham"
    assert _join_location("Hunter - Newcastle", "Newcastle") == "Hunter - Newcastle"
    assert _join_location(None, "") == "Unknown"


def test_chunks_preserve_metadata_and_size(documents, chunks):
    assert len(chunks) >= len(documents)
    for c in chunks:
        body = c.page_content.split("\n", 1)[1] if c.metadata["chunk_index"] else c.page_content
        if c.metadata["source_type"] != "operational_summary":  # kept whole by design
            assert len(body) <= CHUNK_SIZE
        assert {"source_type", "incident_id", "chunk_index", "total_chunks"} <= c.metadata.keys()


def test_summaries_are_never_split(chunks):
    summaries = [c for c in chunks if c.metadata["source_type"] == "operational_summary"]
    assert len(summaries) == 4
    assert all(c.metadata["total_chunks"] == 1 for c in summaries)


def _summary(documents, key):
    return next(d.page_content for d in documents if d.metadata.get("summary_key") == key)


def test_evacuation_summary_lists_every_incident_with_zones(documents):
    import json
    from config import DATA_SOURCES

    incidents = json.loads((DATA_SOURCES["incidents"] / "incidents.json").read_text())
    text = _summary(documents, "evacuation_zones")
    for inc in incidents:
        assert inc["incident_id"] in text
        for zone in inc.get("evacuation_zones", []):
            assert zone in text
    # Active incidents come first, ahead of preparation/resolved
    assert text.index("status ACTIVE") < text.index("status PREPARATION") < text.index("status RESOLVED")


def test_road_closure_summary_lists_every_closed_or_partial_road(documents):
    import csv
    from config import DATA_SOURCES

    rows = list(csv.DictReader(open(DATA_SOURCES["traffic"] / "traffic_status.csv")))
    text = _summary(documents, "road_closures")
    for r in rows:
        assert r["road_name"] in text


def test_continuation_chunks_name_their_parent_document(chunks):
    tails = [c for c in chunks if c.metadata["chunk_index"] > 0]
    assert tails
    for c in tails:
        assert c.page_content.startswith("[Continued] ")
        assert c.metadata["incident_id"] in c.page_content.splitlines()[0]


def test_index_matches_chunks(vector_store, chunks):
    assert vector_store._collection.count() == len(chunks)


def test_index_reloads_when_unchanged_and_rebuilds_when_data_changes(
    chunks, embedding_model, tmp_path, monkeypatch
):
    import ingestion.embeddings as emb

    monkeypatch.setattr(emb, "CHROMA_PERSIST_DIR", str(tmp_path / "idx"))
    small = chunks[:5]
    emb.build_vector_store(small, embedding_model)

    # Unchanged data: loads the persisted index, no duplicates
    store = emb.build_vector_store(small, embedding_model)
    assert store._collection.count() == 5

    # Changed data: fingerprint differs, index is rebuilt to match
    store = emb.build_vector_store(chunks[:7], embedding_model)
    assert store._collection.count() == 7


def test_incident_location_carries_region_and_suburb(documents):
    """Region filters ("Hunter") must reach incident reports, not only traffic and logs."""
    locations = {d.metadata["incident_id"]: d.metadata["location"] for d in documents
                 if d.metadata["source_type"] == "incident_report"}
    assert locations["INC-2024-007"] == "Hunter - Cessnock"
    assert locations["INC-2024-001"] == "Blue Mountains - Katoomba"
    assert all(" - " in loc or loc == "Sydney Coastline" for loc in locations.values())


def test_traffic_delay_has_no_placeholder_values(documents):
    traffic = [d for d in documents if d.metadata["source_type"] == "traffic_status"]
    assert not any("999" in d.page_content for d in traffic)
    cliff = next(d for d in traffic if d.metadata["road_name"] == "Cliff Drive")
    assert "Delay: No estimate (road closed)" in cliff.page_content


def test_road_closure_summary_adds_closures_missing_from_traffic_feed(documents):
    text = _summary(documents, "road_closures")
    missing = text.split("Closures reported in incident records but not in the traffic feed:")[1]
    missing = missing.split("Roads reopened:")[0]
    for road in ("Tomago Road", "Summit Walk", "Marrickville Road", "Station Street Newtown",
                 "Maitland Road", "Mitchell Highway at Dubbo approach"):
        assert road in missing
    # Already in the traffic feed (name differs only in wording) or resolved: not repeated
    for road in ("Pacific Motorway M1 SB", "Mitchell Highway NB", "Coastal esplanade", "Cliff Drive"):
        assert road not in missing
