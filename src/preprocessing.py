import json
import random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_TEMPLATES = {
    "Influenza": {
        "med": "Oseltamivir 75mg twice daily for 5 days and Paracetamol 650mg SOS",
        "followup": "Follow up in 5 days or earlier if fever persists beyond 72 hours",
    },
    "Hypertension": {
        "med": "Amlodipine 5mg once daily in the morning",
        "followup": "Recheck blood pressure in 2 weeks with daily home BP log",
    },
    "Type2Diabetes": {
        "med": "Metformin 500mg twice daily after meals",
        "followup": "Repeat fasting blood glucose and HbA1c in 3 months",
    },
    "Pneumonia": {
        "med": "Amoxicillin-Clavulanate 625mg three times daily for 7 days",
        "followup": "Repeat chest X-ray and clinical review in 7 days",
    },
    "Healthy": {
        "med": "Multivitamin supplement once daily",
        "followup": "Routine annual preventive health checkup in 12 months",
    },
    "Anaemia": {
        "med": "Ferrous Sulfate 200mg once daily with Vitamin C",
        "followup": "Repeat complete blood count and haemoglobin in 4 weeks",
    },
    "Gastroenteritis": {
        "med": "ORS hydration therapy and Ondansetron 4mg as needed",
        "followup": "Return in 3 days if symptoms do not resolve",
    },
    "Migraine": {
        "med": "Sumatriptan 50mg at onset of headache and Naproxen 500mg",
        "followup": "Neurology follow-up in 4 weeks with headache diary",
    },
}

SYMPTOM_COLS = ["Fever", "Cough", "Fatigue", "Breathlessness", "Chest_Pain", "Nausea", "Headache"]


def preprocess_and_validate():
    # 1. Load & validate tabular clinical data
    df = pd.read_csv(RAW_DIR / "aiml_healthcare_symptoms.csv")
    assert df.isnull().sum().sum() == 0, "Unexpected missing values found!"

    # Feature distribution stats
    num_cols = ["Age", "BMI", "BP_Systolic", "BP_Diastolic", "SpO2", "Glucose_mg_dL", "HbA1c"]
    feature_stats = {}
    for col in num_cols:
        feature_stats[col] = {
            "mean": round(float(df[col].mean()), 2),
            "std": round(float(df[col].std()), 2),
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
        }

    # Stratified 70:15:15 split (560 train / 120 val / 120 test per TEST_9)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["Diagnosis"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["Diagnosis"], random_state=42)

    train_df.to_csv(PROCESSED_DIR / "train_symptoms.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val_symptoms.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_symptoms.csv", index=False)

    # 2. Load & deduplicate intent samples
    with open(RAW_DIR / "aiml_labelled_samples.json", "r", encoding="utf-8") as f:
        intent_df = pd.DataFrame(json.load(f))
    raw_intent_count = len(intent_df)
    intent_df["text_clean"] = intent_df["text"].str.strip().str.lower()
    intent_df = intent_df.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
    intent_df.to_csv(PROCESSED_DIR / "clean_intent_samples.csv", index=False)

    # 3. Generate 120 synthetic doctor voice transcripts (90 train + 30 test notes)
    random.seed(42)
    sampled_rows = test_df.sample(n=120, random_state=42).reset_index(drop=True)
    notes = []
    for idx, row in sampled_rows.iterrows():
        diag = row["Diagnosis"]
        active_symptoms = [s.lower().replace("_", " ") for s in SYMPTOM_COLS if row[s] == 1]
        symp_str = ", ".join(active_symptoms) if active_symptoms else "no acute symptoms"
        med = CLINICAL_TEMPLATES[diag]["med"]
        followup = CLINICAL_TEMPLATES[diag]["followup"]

        transcript = (
            f"Patient {row['Patient_ID']}, {row['Age']} year old {row['Gender']}, presents with {symp_str}. "
            f"Vitals show BP {row['BP_Systolic']}/{row['BP_Diastolic']} mmHg, SpO2 {row['SpO2']} percent, "
            f"glucose {row['Glucose_mg_dL']} mg/dL, HbA1c {row['HbA1c']}. "
            f"Clinical assessment confirms diagnosis of {diag}. "
            f"Prescribed {med}. {followup}."
        )
        reference_summary = (
            f"The patient ({row['Age']}y {row['Gender']}) was evaluated for {symp_str} and diagnosed with {diag}. "
            f"Treatment initiated with {med}, with instructions to {followup.lower()}."
        )
        notes.append({
            "note_id": f"NOTE_{idx+1:03d}",
            "split": "train" if idx < 90 else "test",
            "transcript": transcript,
            "entities": {
                "diagnosis": diag,
                "medication": med,
                "follow_up": followup,
            },
            "reference_summary": reference_summary,
        })

    with open(PROCESSED_DIR / "synthetic_clinical_notes.json", "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=2)

    validation_report = {
        "tabular_total_rows": len(df),
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "train_class_counts": train_df["Diagnosis"].value_counts().to_dict(),
        "feature_distributions": feature_stats,
        "intent_raw_rows": raw_intent_count,
        "intent_deduplicated_rows": len(intent_df),
        "synthetic_notes_total": len(notes),
        "synthetic_notes_test": sum(1 for n in notes if n["split"] == "test"),
    }
    with open(PROCESSED_DIR / "week3_preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    print("=== WEEK 3 PREPROCESSING & VALIDATION COMPLETE ===")
    print(json.dumps(validation_report, indent=2))


if __name__ == "__main__":
    preprocess_and_validate()