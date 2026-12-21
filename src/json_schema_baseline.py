import json
import re
from pathlib import Path
from typing import List, Optional
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# 1. Target Pydantic Schema for CareBot Structured JSON Output
class MedicationItem(BaseModel):
    name: str = Field(..., min_length=2)
    dosage: Optional[str] = None
    frequency: Optional[str] = None


class ClinicalStructuredRecord(BaseModel):
    record_id: str
    source_type: str  # "patient_query" or "doctor_transcript"
    clinical_intent_or_diagnosis: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    medications: List[MedicationItem]
    follow_up_action: str
    requires_clinical_escalation: bool
    patient_summary: str = Field(..., min_length=15)


def naive_unstructured_baseline(text: str, idx: int) -> str:
    """Starting-point naive baseline: heuristic string formatting without schema enforcement."""
    # Simulates raw LLM/rule string output that misses nested fields or types on short queries
    return json.dumps({
        "record_id": f"REC_{idx+1:03d}",
        "text": text,
        "diagnosis": "unknown" if "?" in text else "general",
        # Deliberately missing required fields (medications list, follow_up_action, confidence_score)
    })


def run_week5_json_baseline():
    # Step A: Clean & Explore aiml_labelled_samples.json
    with open(RAW_DIR / "aiml_labelled_samples.json", "r", encoding="utf-8") as f:
        raw_samples = json.load(f)

    df = pd.DataFrame(raw_samples)
    raw_count = len(df)

    # Clean whitespace/casing and deduplicate exact normalized queries
    df["text_clean"] = df["text"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    duplicates_removed = int(df.duplicated(subset=["text_clean"]).sum())
    df_clean = df.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)

    # Save cleaned dataset
    df_clean.to_csv(PROCESSED_DIR / "week5_cleaned_intent_samples.csv", index=False)

    # Intent baseline classifier (stratified 75/25 split on 40 unique samples -> 30 train / 10 test)
    X_train, X_test, y_train, y_test = train_test_split(
        df_clean["text_clean"], df_clean["intent"], test_size=0.25, stratify=df_clean["intent"], random_state=42
    )
    vec = TfidfVectorizer(ngram_range=(1, 2))
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(vec.fit_transform(X_train), y_train)
    preds = clf.predict(vec.transform(X_test))

    intent_acc = round(float(accuracy_score(y_test, preds)), 4)
    intent_f1 = round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4)

    # Step B: Evaluate Starting-Point Naive JSON Baseline vs. Target Schema
    naive_valid_count = 0
    schema_valid_count = 0
    field_completeness_scores = []

    required_keys = set(ClinicalStructuredRecord.model_fields.keys())

    for idx, row in df_clean.iterrows():
        # 1. Naive baseline output
        raw_json_str = naive_unstructured_baseline(row["text_clean"], idx)
        parsed = json.loads(raw_json_str)
        present_keys = set(parsed.keys()) & required_keys
        field_completeness_scores.append(len(present_keys) / len(required_keys))
        try:
            ClinicalStructuredRecord(**parsed)
            naive_valid_count += 1
        except ValidationError:
            pass

        # 2. Structured Draft Schema Baseline (with default clinical mapping)
        is_urgent = any(k in row["text_clean"] for k in ["102", "high", "malaria", "shivering", "breathlessness"])
        draft_payload = {
            "record_id": f"REC_{idx+1:03d}",
            "source_type": "patient_query",
            "clinical_intent_or_diagnosis": row["intent"],
            "confidence_score": float(row["confidence"]),
            "medications": [],
            "follow_up_action": "Urgent physician consultation advised" if is_urgent else "Standard outpatient review",
            "requires_clinical_escalation": is_urgent,
            "patient_summary": f"Patient inquiry categorized under {row['intent']} (confidence {row['confidence']:.2f}).",
        }
        try:
            ClinicalStructuredRecord(**draft_payload)
            schema_valid_count += 1
        except ValidationError:
            pass

    n = len(df_clean)
    report = {
        "dataset_exploration": {
            "raw_records": raw_count,
            "duplicates_removed": duplicates_removed,
            "clean_unique_records": n,
            "intent_classes": df_clean["intent"].value_counts().to_dict(),
            "confidence_mean": round(float(df_clean["confidence"].mean()), 4),
            "confidence_std": round(float(df_clean["confidence"].std()), 4),
            "confidence_min": round(float(df_clean["confidence"].min()), 4),
            "confidence_max": round(float(df_clean["confidence"].max()), 4),
        },
        "baseline_metrics": {
            "intent_classification_accuracy": intent_acc,
            "intent_classification_macro_f1": intent_f1,
            "naive_baseline_schema_pass_rate": round(naive_valid_count / n, 4),
            "naive_baseline_field_completeness": round(sum(field_completeness_scores) / n, 4),
            "draft_pydantic_schema_pass_rate": round(schema_valid_count / n, 4),
        },
        "sample_target_json": {
            "record_id": "REC_001",
            "source_type": "patient_query",
            "clinical_intent_or_diagnosis": "fever",
            "confidence_score": 0.92,
            "medications": [],
            "follow_up_action": "Urgent physician consultation advised",
            "requires_clinical_escalation": True,
            "patient_summary": "Patient inquiry categorized under fever (confidence 0.92).",
        },
    }

    with open(PROCESSED_DIR / "week5_json_baseline_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== WEEK 5 STRUCTURED JSON OUTPUT BASELINE REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_week5_json_baseline()