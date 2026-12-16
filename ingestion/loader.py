"""
ingestion/loader.py — Document loading and metadata extraction pipeline.

Research Note:
    Effective metadata tagging is the foundation of metadata-filtered RAG.
    In situational awareness systems, location and agency metadata enables
    query scoping — reducing irrelevant context injection and improving
    response precision (Shi et al., 2023; Gao et al., 2023).

    Document heterogeneity (JSON, CSV, TXT) reflects real-world emergency
    data formats encountered in Australian emergency management systems
    such as AIIMS and WebEOC.
"""

import json
import csv
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from utils.logging import get_logger
from ingestion.summaries import build_operational_summaries
from config import DATA_SOURCES, LOG_FILE, LOG_LEVEL

logger = get_logger(__name__, log_file=LOG_FILE, level=LOG_LEVEL)

# All sources share one severity scale (extreme / high / medium / low) so the
# UI severity filter means the same thing for every document type.
SEVERITY_LEVELS = ("extreme", "high", "medium", "low")

# A full road closure is high operational impact, a partial one medium.
TRAFFIC_SEVERITY = {"closed": "high", "partial": "medium", "open": "low"}


def _join_location(primary: str | None, secondary: str | None) -> str:
    """Combine a specific place and its wider region, e.g. 'Hunter - Hexham'."""
    parts = [p.strip() for p in (primary, secondary) if p and p.strip()]
    if len(parts) == 2 and parts[1].lower() in parts[0].lower():
        parts = parts[:1]
    return " - ".join(parts) or "Unknown"


# ──────────────────────────────────────────────────────────
# JSON LOADERS
# ──────────────────────────────────────────────────────────

def load_incidents(file_path: Path) -> list[Document]:
    """
    Load incident report JSON and extract structured documents with metadata.

    Each incident record is converted to a single LangChain Document with
    rich metadata suitable for downstream metadata-filtered retrieval.

    Args:
        file_path: Path to incidents JSON file.

    Returns:
        List of LangChain Document objects.
    """
    documents: list[Document] = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)

        for record in records:
            # Build human-readable text representation for embedding
            road_closures = "; ".join(record.get("road_closures", [])) or "None reported"
            evac_zones = "; ".join(record.get("evacuation_zones", [])) or "None active"
            resources = "; ".join(record.get("resources_deployed", [])) or "Not specified"

            text_content = (
                f"INCIDENT REPORT: {record.get('title', 'Unknown Incident')}\n"
                f"Incident ID: {record.get('incident_id', 'N/A')}\n"
                f"Time: {record.get('timestamp', 'Unknown')}\n"
                f"Location: {record.get('suburb', 'Unknown')}, {record.get('region', 'Unknown')}, "
                f"{record.get('state', 'NSW')}\n"
                f"Severity: {record.get('severity', 'Unknown').upper()}\n"
                f"Lead Agency: {record.get('agency', 'Unknown')}\n"
                f"Incident Commander: {record.get('incident_commander', 'Not specified')}\n"
                f"Operational Status: {record.get('operational_status', 'Unknown')}\n"
                f"Description: {record.get('description', '')}\n"
                f"Resources Deployed: {resources}\n"
                f"Road Closures: {road_closures}\n"
                f"Evacuation Zones: {evac_zones}\n"
            )

            metadata = {
                "incident_id": record.get("incident_id", "N/A"),
                "source_type": "incident_report",
                # Region first, like traffic records ("Hunter - Cessnock"), so a
                # region filter such as "Hunter" also reaches the incident itself.
                "location": _join_location(record.get("region"), record.get("suburb")),
                "state": record.get("state", "NSW"),
                "agency": record.get("agency", "Unknown"),
                "severity": record.get("severity", "unknown"),
                "timestamp": record.get("timestamp", ""),
                "operational_status": record.get("operational_status", "unknown"),
                "source_file": str(file_path.name),
            }

            documents.append(Document(page_content=text_content, metadata=metadata))

        logger.info(f"Loaded {len(documents)} incident records from {file_path.name}")

    except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
        logger.error(f"Failed to load incidents from {file_path}: {e}")

    return documents


def load_weather_bulletins(file_path: Path) -> list[Document]:
    """
    Load weather bulletin JSON documents with meteorological metadata.

    Args:
        file_path: Path to weather bulletins JSON file.

    Returns:
        List of LangChain Document objects.
    """
    documents: list[Document] = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)

        for record in records:
            warnings = "; ".join(record.get("warnings_active", [])) or "None active"
            relevant = "; ".join(record.get("relevant_incidents", [])) or "None"

            text_content = (
                f"WEATHER BULLETIN: {record.get('bulletin_id', 'N/A')}\n"
                f"Issued by: {record.get('issued_by', 'Bureau of Meteorology')}\n"
                f"Time: {record.get('timestamp', 'Unknown')}\n"
                f"Region: {record.get('region', 'NSW')}\n"
                f"Temperature Max: {record.get('temperature_max', 'N/A')}°C\n"
                f"Wind Speed: {record.get('wind_speed_kmh', 'N/A')} km/h ({record.get('wind_direction', '')})\n"
                f"Humidity: {record.get('humidity_percent', 'N/A')}%\n"
                f"24hr Rainfall: {record.get('rainfall_mm_24hr', 0.0)} mm\n"
                f"Fire Danger Rating: {record.get('fire_danger_rating', 'N/A')}\n"
                f"Warning Level: {record.get('warning_level', 'unknown').upper()}\n"
                f"Active Warnings: {warnings}\n"
                f"Forecast Summary: {record.get('forecast_summary', '')}\n"
                f"Related Incidents: {relevant}\n"
            )

            # Add snow depth if present (alpine incidents)
            if "snow_cm" in record:
                text_content += f"Snowfall Accumulation: {record['snow_cm']} cm\n"

            metadata = {
                "incident_id": record.get("relevant_incidents", ["N/A"])[0]
                if record.get("relevant_incidents")
                else "N/A",
                "source_type": "weather_bulletin",
                "location": record.get("region", "NSW"),
                "state": record.get("state", "NSW"),
                "agency": "Bureau of Meteorology",
                "severity": record.get("warning_level", "unknown"),
                "timestamp": record.get("timestamp", ""),
                "bulletin_id": record.get("bulletin_id", "N/A"),
                "source_file": str(file_path.name),
            }

            documents.append(Document(page_content=text_content, metadata=metadata))

        logger.info(f"Loaded {len(documents)} weather bulletins from {file_path.name}")

    except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
        logger.error(f"Failed to load weather bulletins from {file_path}: {e}")

    return documents


def load_responder_logs(file_path: Path) -> list[Document]:
    """
    Load field responder logs with unit-level operational metadata.

    Args:
        file_path: Path to responder logs JSON file.

    Returns:
        List of LangChain Document objects.
    """
    documents: list[Document] = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)

        for record in records:
            hazards = "; ".join(record.get("hazards_noted", [])) or "None noted"
            equipment = "; ".join(record.get("equipment", [])) or "Not listed"

            text_content = (
                f"RESPONDER FIELD LOG: {record.get('log_id', 'N/A')}\n"
                f"Unit: {record.get('unit_id', 'Unknown')}\n"
                f"Agency: {record.get('agency', 'Unknown')}\n"
                f"Time: {record.get('timestamp', 'Unknown')}\n"
                f"Location: {record.get('location', 'Unknown')}, {record.get('region', 'NSW')}\n"
                f"Deployment Status: {record.get('deployment_status', 'unknown').upper()}\n"
                f"Incident Reference: {record.get('incident_id', 'N/A')}\n"
                f"Personnel Count: {record.get('personnel_count', 'Unknown')}\n"
                f"Resource Notes: {record.get('resource_notes', '')}\n"
                f"Field Observations: {record.get('field_observations', '')}\n"
                f"Hazards Noted: {hazards}\n"
                f"Equipment: {equipment}\n"
            )

            metadata = {
                "incident_id": record.get("incident_id", "N/A"),
                "source_type": "responder_log",
                "location": _join_location(record.get("location"), record.get("region")),
                "state": record.get("state", "NSW"),
                "agency": record.get("agency", "Unknown"),
                # Placeholder; replaced with the linked incident's severity in
                # load_all_documents() so severity filters cover field logs too.
                "severity": "unknown",
                "timestamp": record.get("timestamp", ""),
                "unit_id": record.get("unit_id", "N/A"),
                "deployment_status": record.get("deployment_status", "unknown"),
                "source_file": str(file_path.name),
            }

            documents.append(Document(page_content=text_content, metadata=metadata))

        logger.info(f"Loaded {len(documents)} responder logs from {file_path.name}")

    except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
        logger.error(f"Failed to load responder logs from {file_path}: {e}")

    return documents


# ──────────────────────────────────────────────────────────
# CSV LOADER
# ──────────────────────────────────────────────────────────

def _delay_text(row: dict[str, str]) -> str:
    """
    Readable delay. A blank delay on a closed road means there is no estimate
    (the data used to carry a 999 placeholder, which the model read as a real
    999-minute delay).
    """
    delay = (row.get("delay_minutes") or "").strip()
    if delay:
        return f"{delay} minutes"
    if (row.get("closure_status") or "").strip().lower() == "closed":
        return "No estimate (road closed)"
    return "Not reported"


def load_traffic_status(file_path: Path) -> list[Document]:
    """
    Load traffic status CSV records into LangChain Documents.

    Args:
        file_path: Path to traffic_status.csv file.

    Returns:
        List of LangChain Document objects.
    """
    documents: list[Document] = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                text_content = (
                    f"TRAFFIC STATUS REPORT\n"
                    f"Road: {row.get('road_name', 'Unknown')}\n"
                    f"State: {row.get('state', 'NSW')}\n"
                    f"Region: {row.get('region', 'Unknown')}\n"
                    f"Closure Status: {row.get('closure_status', 'unknown').upper()}\n"
                    f"Closure Type: {row.get('closure_type', 'N/A')}\n"
                    f"Delay: {_delay_text(row)}\n"
                    f"Affected Region: {row.get('affected_region', 'Unknown')}\n"
                    f"Direction Affected: {row.get('direction', 'both')}\n"
                    f"Alternate Route: {row.get('alternate_route', 'None specified')}\n"
                    f"Incident Reference: {row.get('incident_id', 'N/A')}\n"
                    f"Timestamp: {row.get('timestamp', 'Unknown')}\n"
                    f"Notes: {row.get('notes', '')}\n"
                )

                metadata = {
                    "incident_id": row.get("incident_id", "N/A"),
                    "source_type": "traffic_status",
                    "location": _join_location(row.get("region"), row.get("affected_region")),
                    "state": row.get("state", "NSW"),
                    "agency": "Transport for NSW",
                    "severity": TRAFFIC_SEVERITY.get(
                        (row.get("closure_status") or "").strip().lower(), "low"
                    ),
                    "closure_status": row.get("closure_status", "unknown"),
                    "timestamp": row.get("timestamp", ""),
                    "road_name": row.get("road_name", "Unknown"),
                    "source_file": str(file_path.name),
                }

                documents.append(Document(page_content=text_content, metadata=metadata))

        logger.info(f"Loaded {len(documents)} traffic records from {file_path.name}")

    except (FileNotFoundError, csv.Error, KeyError) as e:
        logger.error(f"Failed to load traffic data from {file_path}: {e}")

    return documents


# ──────────────────────────────────────────────────────────
# MASTER LOADER
# ──────────────────────────────────────────────────────────

def load_all_documents() -> list[Document]:
    """
    Discover and load all documents from all configured data source directories.

    Supports automatic discovery of new files without code changes,
    aligning with the scalability requirements for production deployment.

    Returns:
        Combined list of all loaded LangChain Document objects.

    Future Extension:
        - Add real-time streaming document ingestion (Kafka / MQTT topics)
        - BOM API live weather feed ingestion
        - NSW Traffic Management Centre live data API
        - GeoJSON document type support for spatial overlays
    """
    all_documents: list[Document] = []

    # Map file patterns to their loader functions
    loaders = {
        "incidents": {".json": load_incidents},
        "weather": {".json": load_weather_bulletins},
        "responder_reports": {".json": load_responder_logs},
        "traffic": {".csv": load_traffic_status},
    }

    for source_name, path in DATA_SOURCES.items():
        if not path.exists():
            logger.warning(f"Data source directory not found: {path}")
            continue

        source_loaders = loaders.get(source_name, {})

        for file_path in sorted(path.iterdir()):
            suffix = file_path.suffix.lower()
            loader_fn = source_loaders.get(suffix)

            if loader_fn is None:
                logger.debug(f"No loader for file type {suffix}: {file_path.name}")
                continue

            docs = loader_fn(file_path)
            all_documents.extend(docs)

    _inherit_incident_severity(all_documents)

    # Cross-incident roll-ups for list-everything questions (see summaries.py)
    try:
        summaries = build_operational_summaries()
        all_documents.extend(summaries)
        logger.info(f"Generated {len(summaries)} operational summary documents.")
    except Exception as e:
        logger.error(f"Could not generate operational summaries: {e}")

    logger.info(f"Total documents loaded across all sources: {len(all_documents)}")
    return all_documents


def _inherit_incident_severity(documents: list[Document]) -> None:
    """
    Give each responder log the severity of the incident it reports on, so a
    severity filter returns the field logs for those incidents as well.
    """
    incident_severity = {
        d.metadata["incident_id"]: d.metadata.get("severity", "unknown")
        for d in documents
        if d.metadata.get("source_type") == "incident_report"
    }
    for d in documents:
        if d.metadata.get("source_type") == "responder_log":
            d.metadata["severity"] = incident_severity.get(
                d.metadata.get("incident_id"), "unknown"
            )
