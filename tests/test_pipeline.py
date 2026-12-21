import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_engineering import engineer_clinical_features, build_preprocessor, run_week4_experiments


def test_split_integrity():
    train_df = pd.read_csv("data/processed/train_symptoms.csv")
    val_df = pd.read_csv("data/processed/val_symptoms.csv")
    test_df = pd.read_csv("data/processed/test_symptoms.csv")
    assert len(train_df) == 560
    assert len(val_df) == 120
    assert len(test_df) == 120
    assert train_df["Diagnosis"].nunique() == 8


def test_feature_engineering_and_scaling():
    df = pd.read_csv("data/processed/train_symptoms.csv")
    eng = engineer_clinical_features(df)
    for col in ["Pulse_Pressure", "MAP", "Symptom_Count", "Glucose_HbA1c_Ratio"]:
        assert col in eng.columns
        assert eng[col].isnull().sum() == 0

    pre = build_preprocessor()
    X_trans = pre.fit_transform(eng)
    assert X_trans.shape == (560, 19)


def test_zero_convergence_warnings_and_pipeline():
    report = run_week4_experiments()
    assert report["convergence_warnings_count"] == 0
    assert report["model_metrics"]["Decision_Tree_Classifier"]["test_accuracy"] >= 0.80


def test_synthetic_notes_json_schema():
    with open("data/processed/synthetic_clinical_notes.json", "r", encoding="utf-8") as f:
        notes = json.load(f)
    test_notes = [n for n in notes if n["split"] == "test"]
    assert len(test_notes) == 30
    for note in test_notes:
        assert set(note["entities"].keys()) == {"diagnosis", "medication", "follow_up"}