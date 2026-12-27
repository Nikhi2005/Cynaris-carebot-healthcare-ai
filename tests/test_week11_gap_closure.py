import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gap_closure_week11 import build_hardened_nlp, extract_noisy_asr_entities

nlp = build_hardened_nlp()


def test_unpunctuated_asr_boundary():
    out = extract_noisy_asr_entities(
        "Pt 55yo M BP 158/98 diagnosis Hypertension Rx: Tab Amlodipine 5mg OD F/U 2 wks", nlp
    )
    assert out.diagnosis == "Hypertension"
    assert out.medications == ["Tab Amlodipine 5mg OD"]
    assert out.follow_up == "F/U 2 wks"


def test_negated_diagnosis_filtering():
    out = extract_noisy_asr_entities(
        "Patient ruled out for Pneumonia, confirmed Influenza. Started on Oseltamivir 75mg BD. Review in 5 days.", nlp
    )
    assert out.diagnosis == "Influenza"


def test_multi_drug_extraction():
    out = extract_noisy_asr_entities(
        "Diagnosis Type2Diabetes. Advised Metformin 500mg. Also take Atorvastatin 10mg. Repeat HbA1c in 3 months.", nlp
    )
    assert out.medications == ["Metformin 500mg", "Atorvastatin 10mg"]


def test_obfuscated_and_lowercase_phi_redaction():
    out = extract_noisy_asr_entities(
        "patient rohan sharma phone 9 8 7 6 5 4 3 2 1 0 confirmed Migraine. Prescribed Sumatriptan 50mg. Follow up in 4 weeks.",
        nlp,
    )
    assert out.phi_spans_redacted >= 2
    assert "rohan sharma" not in out.patient_summary.lower()
    assert "9 8 7 6 5" not in out.patient_summary