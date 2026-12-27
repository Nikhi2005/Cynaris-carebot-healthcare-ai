import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.healthcare_nlp_pipeline import build_healthcare_nlp_engine, extract_and_summarize

nlp = build_healthcare_nlp_engine()


def test_end_to_end_p109_extraction_and_summary():
    note = (
        "Patient P109 (Rohan Sharma, DOB 14/05/1982) visited Apollo Clinic Bengaluru. "
        "Clinical assessment confirms diagnosis of Influenza. "
        "Prescribed Oseltamivir 75mg twice daily for 5 days. Follow up in 5 days."
    )
    out = extract_and_summarize(note, "NOTE_109", nlp)
    assert out.diagnosis == "Influenza"
    assert "Oseltamivir 75mg" in out.medication
    assert "75mg twice daily" in out.dosage_regimen
    assert out.no_real_patient_data_used is True
    assert "Rohan Sharma" not in json.dumps(out.model_dump())


def test_medical_eponym_preservation_in_nlp():
    note = (
        "Patient P305 evaluated for Addison crisis and Parkinson history. "
        "Clinical assessment confirms diagnosis of Hypertension. "
        "Prescribed Amlodipine 5mg once daily. Recheck blood pressure in 2 weeks."
    )
    out = extract_and_summarize(note, "NOTE_305", nlp)
    assert out.diagnosis == "Hypertension"
    assert "Amlodipine 5mg" in out.medication


def test_pydantic_json_schema_serialization():
    note = (
        "Patient P412 confirms diagnosis of Type2Diabetes. "
        "Prescribed Metformin 500mg twice daily after meals. Repeat HbA1c in 3 months."
    )
    out = extract_and_summarize(note, "NOTE_412", nlp)
    payload = json.loads(out.model_dump_json())
    expected_keys = {
        "note_id", "diagnosis", "medication", "dosage_regimen",
        "follow_up", "patient_summary", "no_real_patient_data_used", "phi_spans_redacted",
    }
    assert expected_keys.issubset(set(payload.keys()))