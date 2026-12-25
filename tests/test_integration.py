import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import app

client = TestClient(app)


def test_api_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_api_summarize_and_phi_redaction():
    payload = {
        "note_id": "INT_001",
        "transcript": (
            "Patient P109 (Rohan Sharma, DOB 14/05/1982, Phone +91-9876543210) visited Apollo Clinic Bengaluru. "
            "Clinical assessment confirms diagnosis of Type2Diabetes. "
            "Prescribed Metformin 500mg twice daily after meals. Repeat fasting blood glucose and HbA1c in 3 months."
        ),
    }
    resp = client.post("/api/v1/summarize", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["diagnosis"] == "Type2Diabetes"
    assert "Metformin 500mg" in data["medication"]
    assert "3 months" in data["follow_up"]
    assert data["no_real_patient_data_used"] is True
    assert data["phi_spans_redacted"] >= 5

    # Guarantee zero PII/PHI leaked into API JSON output
    raw_out = json.dumps(data)
    for forbidden in ["P109", "Rohan Sharma", "14/05/1982", "+91-9876543210", "Apollo Clinic"]:
        assert forbidden not in raw_out


def test_clinical_eponym_not_over_redacted():
    payload = {
        "note_id": "INT_002",
        "transcript": (
            "Patient P502 evaluated for Parkinson tremor and Apgar history. "
            "Clinical assessment confirms diagnosis of Migraine. "
            "Prescribed Sumatriptan 50mg at onset. Neurology follow-up in 4 weeks."
        ),
    }
    resp = client.post("/api/v1/summarize", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["diagnosis"] == "Migraine"
    assert "Sumatriptan 50mg" in data["medication"]