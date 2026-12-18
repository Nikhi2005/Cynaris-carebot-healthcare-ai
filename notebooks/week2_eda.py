import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def run_week2_eda():
    # 1. Load tabular clinical symptoms dataset
    df_csv = pd.read_csv(RAW_DIR / "aiml_healthcare_symptoms.csv")
    
    # 2. Load labelled text intent dataset
    with open(RAW_DIR / "aiml_labelled_samples.json", "r", encoding="utf-8") as f:
        df_json = pd.DataFrame(json.load(f))

    print("=== 1. TABULAR DATASET (aiml_healthcare_symptoms.csv) ===")
    print(f"Shape: {df_csv.shape[0]} rows, {df_csv.shape[1]} columns")
    print(f"Missing values: {df_csv.isnull().sum().sum()}")
    print("\nFeature Data Types:")
    print(df_csv.dtypes)
    print("\nDiagnosis Class Balance:")
    print(df_csv["Diagnosis"].value_counts())

    print("\n=== 2. TEXT INTENT DATASET (aiml_labelled_samples.json) ===")
    print(f"Shape: {df_json.shape[0]} rows, {df_json.shape[1]} columns")
    print(f"Exact duplicate rows: {df_json.duplicated().sum()}")
    print(f"Duplicate text prompts: {df_json['text'].duplicated().sum()}")
    print("\nIntent Class Balance:")
    print(df_json["intent"].value_counts())
    print("\nConfidence Score Summary:")
    print(df_json["confidence"].describe().round(3))

    # Save summary report to processed folder
    report = {
        "csv_rows": int(df_csv.shape[0]),
        "csv_cols": int(df_csv.shape[1]),
        "csv_class_balance": df_csv["Diagnosis"].value_counts().to_dict(),
        "json_rows": int(df_json.shape[0]),
        "json_class_balance": df_json["intent"].value_counts().to_dict(),
        "json_duplicate_texts": int(df_json["text"].duplicated().sum()),
    }
    with open(OUT_DIR / "week2_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved EDA summary to data/processed/week2_eda_summary.json")

if __name__ == "__main__":
    run_week2_eda()