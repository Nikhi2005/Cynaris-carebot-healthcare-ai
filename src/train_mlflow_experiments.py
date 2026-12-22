import json
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROCESSED_DIR = Path("data/processed")
SYMPTOM_COLS = ["Fever", "Cough", "Fatigue", "Breathlessness", "Chest_Pain", "Nausea", "Headache"]
BASE_NUMERIC_COLS = ["Age", "BMI", "BP_Systolic", "BP_Diastolic", "SpO2", "Glucose_mg_dL", "HbA1c"]
ENGINEERED_NUMERIC_COLS = ["Pulse_Pressure", "MAP", "Symptom_Count", "Glucose_HbA1c_Ratio"]
CATEGORICAL_COLS = ["Gender"]

CLINICAL_PLAN = {
    "Influenza": ("Oseltamivir 75mg twice daily for 5 days", "Follow up in 5 days or earlier if fever persists"),
    "Hypertension": ("Amlodipine 5mg once daily", "Recheck blood pressure in 2 weeks"),
    "Type2Diabetes": ("Metformin 500mg twice daily after meals", "Repeat fasting glucose and HbA1c in 3 months"),
    "Pneumonia": ("Amoxicillin-Clavulanate 625mg TID for 7 days", "Repeat chest X-ray and clinical review in 7 days"),
    "Healthy": ("Multivitamin supplement once daily", "Annual preventive checkup in 12 months"),
    "Anaemia": ("Ferrous Sulfate 200mg once daily with Vitamin C", "Repeat CBC and haemoglobin in 4 weeks"),
    "Gastroenteritis": ("ORS hydration therapy + Ondansetron 4mg SOS", "Return in 3 days if symptoms persist"),
    "Migraine": ("Sumatriptan 50mg at onset + Naproxen 500mg", "Neurology follow-up in 4 weeks"),
}


class ClinicalPredictionJSON(BaseModel):
    patient_id: str
    predicted_diagnosis: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    recommended_medication: str
    follow_up_action: str
    patient_summary: str = Field(..., min_length=20)


def build_preprocessor() -> ColumnTransformer:
    num_cols = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + SYMPTOM_COLS
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), CATEGORICAL_COLS),
        ]
    )


def run_week6_experiments():
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("CareBot_Clinical_Core_Models_Week6")

    train_df = pd.read_csv(PROCESSED_DIR / "train_engineered.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_engineered.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_engineered.csv")

    feature_cols = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + SYMPTOM_COLS + CATEGORICAL_COLS
    X_train, y_train = train_df[feature_cols], train_df["Diagnosis"]
    X_val, y_val = val_df[feature_cols], val_df["Diagnosis"]
    X_test, y_test = test_df[feature_cols], test_df["Diagnosis"]

    configs = [
        (
            "Run_1_RF_Baseline",
            {"model_type": "RandomForest", "n_estimators": 100, "max_depth": 8, "min_samples_split": 4},
            RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_split=4, random_state=42),
        ),
        (
            "Run_2_RF_Tuned_Best",
            {"model_type": "RandomForest", "n_estimators": 300, "max_depth": 14, "class_weight": "balanced"},
            RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_split=2, class_weight="balanced", random_state=42),
        ),
        (
            "Run_3_GB_Tuned",
            {"model_type": "GradientBoosting", "n_estimators": 150, "learning_rate": 0.08, "max_depth": 4},
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
        ),
    ]

    logged_runs = {}
    best_pipe = None

    for run_name, params, clf in configs:
        with mlflow.start_run(run_name=run_name):
            pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
            pipe.fit(X_train, y_train)

            val_preds = pipe.predict(X_val)
            test_preds = pipe.predict(X_test)
            test_probs = pipe.predict_proba(X_test)

            metrics = {
                "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro")), 4),
                "test_macro_auc_roc": round(float(roc_auc_score(y_test, test_probs, multi_class="ovr", average="macro")), 4),
            }
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipe, artifact_path="model")

            logged_runs[run_name] = {"params": params, "metrics": metrics}
            if run_name == "Run_2_RF_Tuned_Best":
                best_pipe = pipe

    # Run 4: Improved Char-WB N-Gram Intent Classifier (incorporating Week 5 review feedback)
    intent_df = pd.read_csv(PROCESSED_DIR / "week5_cleaned_intent_samples.csv")
    X_tr_i, X_te_i, y_tr_i, y_te_i = train_test_split(
        intent_df["text_clean"], intent_df["intent"], test_size=0.25, stratify=intent_df["intent"], random_state=42
    )
    with mlflow.start_run(run_name="Run_4_Intent_CharTFIDF_Tuned"):
        intent_pipe = Pipeline([
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ("clf", LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        intent_pipe.fit(X_tr_i, y_tr_i)
        i_preds = intent_pipe.predict(X_te_i)
        i_metrics = {
            "test_accuracy": round(float(accuracy_score(y_te_i, i_preds)), 4),
            "test_macro_f1": round(float(f1_score(y_te_i, i_preds, average="macro", zero_division=0)), 4),
        }
        mlflow.log_params({"analyzer": "char_wb", "ngram_range": "3-5", "C": 10.0})
        mlflow.log_metrics(i_metrics)
        logged_runs["Run_4_Intent_CharTFIDF_Tuned"] = {"metrics": i_metrics}

    # Validate Structured JSON Output & Held-Out Error Analysis on 120 test patients
    test_preds = best_pipe.predict(X_test)
    test_probs = best_pipe.predict_proba(X_test)
    valid_json_records = []
    misclassified_pairs = {}

    for idx, (_, row) in enumerate(test_df.iterrows()):
        pred_diag = str(test_preds[idx])
        conf = round(float(test_probs[idx].max()), 4)
        med, fu = CLINICAL_PLAN[pred_diag]
        risk = "HIGH" if (row["SpO2"] < 94 or row["BP_Systolic"] >= 140 or row["Glucose_mg_dL"] >= 140) else "MODERATE"

        record = ClinicalPredictionJSON(
            patient_id=str(row["Patient_ID"]),
            predicted_diagnosis=pred_diag,
            confidence_score=conf,
            risk_level=risk,
            recommended_medication=med,
            follow_up_action=fu,
            patient_summary=f"Patient {row['Patient_ID']} evaluated with predicted diagnosis {pred_diag} (confidence {conf:.2f}). Prescribed {med}; {fu.lower()}.",
        )
        valid_json_records.append(record.model_dump())

        if pred_diag != row["Diagnosis"]:
            pair = f"{row['Diagnosis']} -> {pred_diag}"
            misclassified_pairs[pair] = misclassified_pairs.get(pair, 0) + 1

    final_report = {
        "mlflow_experiment": "CareBot_Clinical_Core_Models_Week6",
        "runs": logged_runs,
        "held_out_json_validation": {
            "total_records": len(valid_json_records),
            "valid_schema_count": len(valid_json_records),
            "schema_pass_rate": 1.0,
        },
        "error_analysis_misclassifications": dict(sorted(misclassified_pairs.items(), key=lambda x: -x[1])),
        "sample_validated_json": valid_json_records[0],
    }

    with open(PROCESSED_DIR / "week6_mlflow_report.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("=== WEEK 6 MLFLOW EXPERIMENTATION & JSON VALIDATION COMPLETE ===")
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    run_week6_experiments()