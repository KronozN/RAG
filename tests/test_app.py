"""Streamlit UI flow, driven headlessly with streamlit.testing (fake LLM)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import FakeLLM

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REPLY = "**OPERATIONAL SUMMARY:**\nCliff Drive is closed [Source 1]."


@pytest.fixture
def app(monkeypatch, tmp_path):
    import ingestion.embeddings as emb
    import models.llm as llm_module

    monkeypatch.setattr(emb, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(llm_module, "load_model", lambda: FakeLLM(reply=REPLY))
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_starts_with_submit_disabled(app):
    assert _button(app, "🚀 SUBMIT QUERY").disabled
    assert any("INITIALISE SYSTEM" in i.value for i in app.info)


def test_agency_filter_lists_every_agency_in_data(app):
    agency = next(s for s in app.sidebar.selectbox if "Agency" in s.label)
    assert "Transport for NSW" in agency.options
    assert "Bureau of Meteorology" in agency.options


def test_example_query_fills_box_and_survives_rerun(app):
    _button(app, "List closed roads affecting responders.").click().run()
    assert app.text_area(key="query_text").value == "List closed roads affecting responders."
    app.run()  # an unrelated rerun must not wipe the query
    assert app.text_area(key="query_text").value == "List closed roads affecting responders."


def test_full_query_flow(app):
    _button(app, "⚡ INITIALISE SYSTEM").click().run()
    assert not app.exception
    assert any("SYSTEM ONLINE" in s.value for s in app.success)

    _button(app, "List closed roads affecting responders.").click().run()
    _button(app, "🚀 SUBMIT QUERY").click().run()
    assert not app.exception

    rendered = " ".join(m.value for m in app.markdown)
    assert "Cliff Drive is closed" in rendered
    assert "Source Citations" in rendered

    _button(app, "🗑 Clear").click().run()
    assert app.text_area(key="query_text").value == ""
    assert "Cliff Drive is closed" not in " ".join(m.value for m in app.markdown)
