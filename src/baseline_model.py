import json
import re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_recall_fscore_support

PROCESSED_DIR = Path("data/processed")


def rule_and_tfidf_ner_baseline(train_notes, test_notes):
    """Baseline 1: TF-IDF Diagnosis Classifier + Rule-Based Regex Extractor for Meds & Follow-up."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500)
    X_train = vec.fit_transform([n["transcript"] for n in train_notes])
    y_train = [n["entities"]["diagnosis"] for n in train_notes]

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)

    X_test = vec.transform([n["transcript"] for n in test_notes])
    pred_diagnoses = clf.predict(X_test)

    results = []
    diag_hits, med_hits, followup_hits, valid_json_count = 0, 0, 0, 0
    rouge_l_scores = []

    for note, pred_diag in zip(test_notes, pred_diagnoses):
        text = note["transcript"]
        med_match = re.search(r"Prescribed\s+(.*?)\.\s+(Follow up|Recheck|Repeat|Routine|Return|Neurology)", text)
        pred_med = med_match.group(1).strip() if med_match else ""

        fu_match = re.search(r"((?:Follow up|Recheck|Repeat|Routine|Return|Neurology)[^.]*)\.", text)
        pred_fu = fu_match.group(1).strip() if fu_match else ""

        # Template-based extractive summary baseline
        gen_summary = (
            f"Patient diagnosed with {pred_diag}. "
            f"Prescribed {pred_med}. {pred_fu}."
        )

        structured_record = {
            "note_id": note["note_id"],
            "diagnosis": pred_diag,
            "medication": pred_med,
            "follow_up": pred_fu,
            "patient_summary": gen_summary,
        }

        # Validate JSON serialization
        try:
            json_str = json.dumps(structured_record)
            parsed = json.loads(json_str)
            if all(k in parsed and parsed[k] for k in ["diagnosis", "medication", "follow_up", "patient_summary"]):
                valid_json_count += 1
        except Exception:
            pass

        gt = note["entities"]
        if pred_diag == gt["diagnosis"]:
            diag_hits += 1
        if pred_med == gt["medication"]:
            med_hits += 1
        if pred_fu == gt["follow_up"]:
            followup_hits += 1

        # Token overlap F1 (ROUGE-1/L proxy)
        ref_tokens = set(note["reference_summary"].lower().split())
        gen_tokens = set(gen_summary.lower().split())
        overlap = len(ref_tokens & gen_tokens)
        prec = overlap / len(gen_tokens) if gen_tokens else 0
        rec = overlap / len(ref_tokens) if ref_tokens else 0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0
        rouge_l_scores.append(f1)

        results.append(structured_record)

    n = len(test_notes)
    return {
        "test_notes_evaluated": n,
        "diagnosis_accuracy": round(diag_hits / n, 4),
        "medication_exact_match": round(med_hits / n, 4),
        "followup_exact_match": round(followup_hits / n, 4),
        "json_schema_validity_rate": round(valid_json_count / n, 4),
        "mean_summary_token_f1": round(sum(rouge_l_scores) / n, 4),
    }, results


def tabular_diagnostic_baseline():
    """Baseline 2: Multi-class Logistic Regression on 70:15:15 clinical features split."""
    train_df = pd.read_csv(PROCESSED_DIR / "train_symptoms.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_symptoms.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_symptoms.csv")

    for df in (train_df, val_df, test_df):
        df["Gender_Enc"] = (df["Gender"] == "M").astype(int)

    feature_cols = [
        "Age", "Gender_Enc", "Fever", "Cough", "Fatigue", "Breathlessness",
        "Chest_Pain", "Nausea", "Headache", "BMI", "BP_Systolic", "BP_Diastolic",
        "SpO2", "Glucose_mg_dL", "HbA1c"
    ]

    clf = LogisticRegression(max_iter=2000, random_state=42)
    clf.fit(train_df[feature_cols], train_df["Diagnosis"])

    val_preds = clf.predict(val_df[feature_cols])
    test_preds = clf.predict(test_df[feature_cols])
    test_probs = clf.predict_proba(test_df[feature_cols])

    val_acc = accuracy_score(val_df["Diagnosis"], val_preds)
    test_acc = accuracy_score(test_df["Diagnosis"], test_preds)
    test_f1 = f1_score(test_df["Diagnosis"], test_preds, average="macro")
    test_auc = roc_auc_score(test_df["Diagnosis"], test_probs, multi_class="ovr", average="macro")

    return {
        "val_accuracy": round(float(val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
        "test_macro_auc_roc": round(float(test_auc), 4),
    }


if __name__ == "__main__":
    with open(PROCESSED_DIR / "synthetic_clinical_notes.json", "r", encoding="utf-8") as f:
        all_notes = json.load(f)

    train_notes = [n for n in all_notes if n["split"] == "train"]
    test_notes = [n for n in all_notes if n["split"] == "test"]

    nlp_metrics, sample_outputs = rule_and_tfidf_ner_baseline(train_notes, test_notes)
    tab_metrics = tabular_diagnostic_baseline()

    benchmark = {
        "nlp_pipeline_baseline_30_notes": nlp_metrics,
        "tabular_diagnostic_baseline": tab_metrics,
        "sample_json_output": sample_outputs[0],
    }

    with open(PROCESSED_DIR / "week3_baseline_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    print("=== WEEK 3 BASELINE BENCHMARK REPORT ===")
    print(json.dumps(benchmark, indent=2))