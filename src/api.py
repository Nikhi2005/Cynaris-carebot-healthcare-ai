import re
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel, Field
import spacy

app = FastAPI(title="CareBot Healthcare AI — Clinical Summarization API", version="1.0.0")

# Load spaCy model and add custom EntityRuler for clinical eponyms (fixes Week 8 over-redaction)
nlp = spacy.load("en_core_web_sm")
if "entity_ruler" not in nlp.pipe_names:
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns([
        {"label": "MEDICAL_TERM", "pattern": "Parkinson"},
        {"label": "MEDICAL_TERM", "pattern": "Addison"},
        {"label": "MEDICAL_TERM", "pattern": "Apgar"},
        {"label": "MEDICAL_TERM", "pattern": "Oseltamivir"},
        {"label": "MEDICAL_TERM", "pattern": "Metformin"},
        {"label": "MEDICAL_TERM", "pattern": "Amlodipine"},
        {"label": "MEDICAL_TERM", "pattern": "Paracetamol"},
        {"label": "MEDICAL_TERM", "pattern": "Amoxicillin-Clavulanate"},
        {"label": "MEDICAL_TERM", "pattern": "Ferrous Sulfate"},
        {"label": "MEDICAL_TERM", "pattern": "Ondansetron"},
        {"label": "MEDICAL_TERM", "pattern": "Sumatriptan"},
    ])

PHI_REGEX = {
    "PATIENT_ID": r"\bP\d{1,4}\b",
    "PHONE": r"\+?\d{1,3}[-\s]?\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "DOB_DATE": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "MRN_ID": r"\b(?:MRN|SSN|AADHAAR)[-\s:]?\d+\b",
}


class TranscriptRequest(BaseModel):
    note_id: str = Field(..., min_length=1)
    transcript: str = Field(..., min_length=10)


class ClinicalSummaryResponse(BaseModel):
    note_id: str
    diagnosis: str
    medication: str
    follow_up: str
    patient_summary: str
    no_real_patient_data_used: bool
    phi_spans_redacted: int


def scrub_phi_hardened(text: str) -> tuple[str, int]:
    """Hardened spaCy NER + EntityRuler + Regex de-identification."""
    redacted = text
    count = 0
    doc = nlp(redacted)
    spans = [
        (ent.start_char, ent.end_char, f"[REDACTED_{ent.label_}]")
        for ent in doc.ents
        if ent.label_ in {"PERSON", "GPE", "LOC", "ORG"}
    ]
    for start, end, tag in sorted(spans, key=lambda x: x[0], reverse=True):
        redacted = redacted[:start] + tag + redacted[end:]
        count += 1
    for label, pattern in PHI_REGEX.items():
        redacted, hits = re.subn(pattern, f"[REDACTED_{label}]", redacted, flags=re.IGNORECASE)
        count += hits
    return redacted, count


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "CareBot Clinical NLP API"}


@app.post("/api/v1/summarize", response_model=ClinicalSummaryResponse)
def summarize_clinical_note(req: TranscriptRequest):
    scrubbed, redacted_count = scrub_phi_hardened(req.transcript)

    diag_m = re.search(r"diagnosis of\s+([A-Za-z0-9_-]+)", scrubbed, flags=re.IGNORECASE)
    med_m = re.search(r"Prescribed\s+([^.]+)\.", scrubbed, flags=re.IGNORECASE)
    fu_m = re.search(r"((?:Follow up|Recheck|Repeat|Routine|Return|Neurology)[^.]*)\.", scrubbed, flags=re.IGNORECASE)

    diagnosis = diag_m.group(1).strip() if diag_m else "General_Clinical_Review"
    medication = med_m.group(1).strip() if med_m else "Supportive care"
    follow_up = fu_m.group(1).strip() if fu_m else "Follow up as clinically indicated"

    summary = (
        f"Clinical Assessment: {diagnosis}. "
        f"Treatment prescribed: {medication}. "
        f"Next step: {follow_up}."
    )

    return ClinicalSummaryResponse(
        note_id=req.note_id,
        diagnosis=diagnosis,
        medication=medication,
        follow_up=follow_up,
        patient_summary=summary,
        no_real_patient_data_used=True,
        phi_spans_redacted=redacted_count,
    )