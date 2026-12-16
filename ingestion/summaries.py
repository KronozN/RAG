"""
ingestion/summaries.py — Cross-incident roll-up documents.

Why this exists:
    Dense retrieval returns the k chunks most similar to a query. That works
    for "what is happening at Dubbo?" but fails for list-everything questions
    ("what evacuation zones are currently active?"): every incident's tail
    chunk contains an "Evacuation Zones:" line, including ones that say
    "None active", so they all score alike and only a handful fit in the top
    k. The model then answers from a partial picture without knowing it.

    Roll-ups fix that by indexing one compact document per cross-cutting
    field, generated from the structured source records at load time (so they
    can never drift from the data). A list-type question retrieves the single
    complete roll-up instead of scattered fragments, and the result stays
    small enough for a local model's context window.

    Roll-ups are never split into chunks and carry source_type
    "operational_summary", so location/agency/severity filters (which target
    specific records) naturally exclude them.
"""

import csv
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from config import DATA_SOURCES

SUMMARY_SOURCE_TYPE = "operational_summary"


def _read_json(directory: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            with open(path, encoding="utf-8") as f:
                records.extend(json.load(f))
    return records


def _read_csv(directory: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if directory.exists():
        for path in sorted(directory.glob("*.csv")):
            with open(path, encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    return rows


def _summary(title: str, key: str, lines: list[str], timestamps: list[str]) -> Document:
    text = "\n".join([f"OPERATIONAL SUMMARY: {title}", "Covers: all incidents in the dataset", *lines])
    return Document(
        page_content=text + "\n",
        metadata={
            "incident_id": "ALL",
            "source_type": SUMMARY_SOURCE_TYPE,
            "summary_key": key,
            "location": "All NSW incidents",
            "state": "NSW",
            "agency": "Multiple agencies",
            "severity": "summary",
            "timestamp": max(timestamps, default=""),
            "source_file": "generated",
        },
    )


def _incident_label(inc: dict[str, Any]) -> str:
    return (
        f"{inc.get('incident_id', 'N/A')} {inc.get('title', 'Unknown')} "
        f"({inc.get('suburb', 'Unknown')}, severity {inc.get('severity', 'unknown').upper()})"
    )


def evacuation_summary(incidents: list[dict[str, Any]]) -> Document:
    by_status: dict[str, list[str]] = {}
    without: list[str] = []
    for inc in incidents:
        zones = inc.get("evacuation_zones") or []
        if not zones:
            without.append(inc.get("incident_id", "N/A"))
            continue
        status = str(inc.get("operational_status", "unknown")).lower()
        by_status.setdefault(status, []).append(f"- {_incident_label(inc)}: {'; '.join(zones)}")

    lines: list[str] = []
    # Active first: that is what "currently active" questions are about
    for status in sorted(by_status, key=lambda s: (s != "active", s)):
        lines.append(f"Incidents with status {status.upper()} and evacuation zones:")
        lines.extend(by_status[status])
    lines.append(f"Incidents with no evacuation zones: {', '.join(without) or 'none'}")
    return _summary(
        "EVACUATION ZONES AND EVACUATION ORDERS ACROSS ALL INCIDENTS",
        "evacuation_zones",
        lines,
        [i.get("timestamp", "") for i in incidents],
    )


def _road_key(text: str) -> str:
    """First three words of a road name, without notes in brackets."""
    words = re.sub(r"\(.*?\)", "", text).lower().split()
    return " ".join(words[:3])


def _closures_missing_from_traffic(
    incidents: list[dict[str, Any]], traffic: list[dict[str, str]]
) -> list[str]:
    """
    Closures an active incident reports that the traffic feed does not carry.

    The two sources are maintained separately and drift apart (e.g. Tomago
    Road appears only in INC-2024-003). Without this, the roll-up, built
    from the traffic feed alone, silently omits those roads. A closure counts
    as covered when a traffic row for the same incident names the same road
    (compared on its first three words, so "Pacific Motorway M1 SB" matches
    "Pacific Motorway M1 Southbound").
    """
    lines: list[str] = []
    for inc in incidents:
        if str(inc.get("operational_status", "")).lower() == "resolved":
            continue
        incident_id = inc.get("incident_id")
        covered = {_road_key(r.get("road_name", "")) for r in traffic
                   if r.get("incident_id") == incident_id}
        for closure in inc.get("road_closures") or []:
            if _road_key(closure) not in covered:
                lines.append(f"- {closure}, incident {incident_id} ({inc.get('suburb', 'Unknown')})")
    return lines


def road_closure_summary(
    traffic: list[dict[str, str]], incidents: list[dict[str, Any]] | None = None
) -> Document:
    lines: list[str] = []
    for status in ("closed", "partial"):
        rows = [r for r in traffic if r.get("closure_status", "").lower() == status]
        if not rows:
            continue
        lines.append(f"Roads {'fully CLOSED' if status == 'closed' else 'PARTIALLY closed'}:")
        for r in rows:
            alt = r.get("alternate_route", "")
            lines.append(
                f"- {r.get('road_name')} ({r.get('affected_region')}, {r.get('region')}) "
                f"{r.get('closure_type')}, incident {r.get('incident_id')}"
                + (f"; alternate: {alt}" if alt and alt != "N/A" else "")
            )
    missing = _closures_missing_from_traffic(incidents or [], traffic)
    if missing:
        lines.append("Closures reported in incident records but not in the traffic feed:")
        lines.extend(missing)
    reopened = [r.get("road_name", "") for r in traffic if r.get("closure_status", "").lower() == "open"]
    lines.append(f"Roads reopened: {', '.join(reopened) or 'none'}")
    return _summary(
        "ROAD CLOSURES AFFECTING RESPONDERS ACROSS ALL INCIDENTS",
        "road_closures",
        lines,
        [r.get("timestamp", "") for r in traffic]
        + [i.get("timestamp", "") for i in incidents or []],
    )


def incident_status_summary(incidents: list[dict[str, Any]]) -> Document:
    lines = [
        f"- {_incident_label(inc)}: status {str(inc.get('operational_status', 'unknown')).upper()}, "
        f"lead agency {inc.get('agency', 'Unknown')}"
        for inc in incidents
    ]
    return _summary(
        "INCIDENT STATUS BOARD: ALL CURRENT AND RECENT INCIDENTS",
        "incident_status",
        lines,
        [i.get("timestamp", "") for i in incidents],
    )


def deployment_summary(logs: list[dict[str, Any]]) -> Document:
    lines = [
        f"- {log.get('unit_id')} ({log.get('agency')}): {str(log.get('deployment_status', 'unknown')).upper()}, "
        f"{log.get('personnel_count', '?')} personnel at {log.get('location')}, "
        f"incident {log.get('incident_id')}"
        for log in logs
    ]
    return _summary(
        "AGENCY AND UNIT DEPLOYMENT BOARD ACROSS ALL INCIDENTS",
        "deployment",
        lines,
        [log.get("timestamp", "") for log in logs],
    )


def build_operational_summaries() -> list[Document]:
    """Generate the roll-up documents from the raw data files."""
    incidents = _read_json(DATA_SOURCES["incidents"])
    traffic = _read_csv(DATA_SOURCES["traffic"])
    logs = _read_json(DATA_SOURCES["responder_reports"])

    summaries: list[Document] = []
    if incidents:
        summaries += [evacuation_summary(incidents), incident_status_summary(incidents)]
    if traffic or incidents:
        summaries.append(road_closure_summary(traffic, incidents))
    if logs:
        summaries.append(deployment_summary(logs))
    return summaries
