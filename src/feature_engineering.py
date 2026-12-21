import json
import warnings
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROCESSED_DIR = Path("data/processed")

SYMPTOM_COLS = ["Fever", "Cough", "Fatigue", "Breathlessness", "Chest_Pain", "Nausea", "Headache"]
BASE_NUMERIC_COLS = ["Age", "BMI", "BP_Systolic", "BP_Diastolic", "SpO2", "Glucose_mg_dL", "HbA1c"]
ENGINEERED_NUMERIC_COLS = ["Pulse_Pressure", "MAP", "Symptom_Count", "Glucose_HbA1c_Ratio"]
CATEGORICAL_COLS = ["Gender"]


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create clinically meaningful interaction and composite features."""
    out = df.copy()
    out["Pulse_Pressure"] = out["BP_Systolic"] - out["BP_Diastolic"]
    out["MAP"] = (out["BP_Systolic"] + 2.0 * out["BP_Diastolic"]) / 3.0
    out["Symptom_Count"] = out[SYMPTOM_COLS].sum(axis=1)
    out["Glucose_HbA1c_Ratio"] = out["Glucose_mg_dL"] / out["HbA1c"].replace(0, 1e-5)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Pipeline handling null imputation, numeric scaling, and categorical encoding."""
    num_features = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + SYMPTOM_COLS
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )


def run_week4_experiments():
    train_raw = pd.read_csv(PROCESSED_DIR / "train_symptoms.csv")
    val_raw = pd.read_csv(PROCESSED_DIR / "val_symptoms.csv")
    test_raw = pd.read_csv(PROCESSED_DIR / "test_symptoms.csv")

    train_df = engineer_clinical_features(train_raw)
    val_df = engineer_clinical_features(val_raw)
    test_df = engineer_clinical_features(test_raw)

    # Save engineered datasets
    train_df.to_csv(PROCESSED_DIR / "train_engineered.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val_engineered.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_engineered.csv", index=False)

    feature_cols = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS + SYMPTOM_COLS + CATEGORICAL_COLS
    X_train, y_train = train_df[feature_cols], train_df["Diagnosis"]
    X_val, y_val = val_df[feature_cols], val_df["Diagnosis"]
    X_test, y_test = test_df[feature_cols], test_df["Diagnosis"]

    models = {
        "Scaled_Logistic_Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Decision_Tree_Classifier": DecisionTreeClassifier(max_depth=6, min_samples_split=5, random_state=42),
    }

    results = {}
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        for name, clf in models.items():
            pipe = Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", clf)])
            pipe.fit(X_train, y_train)

            val_preds = pipe.predict(X_val)
            test_preds = pipe.predict(X_test)
            test_probs = pipe.predict_proba(X_test)

            # One-hot target matrix for multi-class probability Brier/RMSE check
            y_test_dummies = pd.get_dummies(y_test).reindex(columns=pipe.classes_, fill_value=0).values
            prob_rmse = float(mean_squared_error(y_test_dummies, test_probs) ** 0.5)

            results[name] = {
                "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro")), 4),
                "test_macro_auc_roc": round(float(roc_auc_score(y_test, test_probs, multi_class="ovr", average="macro")), 4),
                "probability_rmse": round(prob_rmse, 4),
            }

        convergence_warnings = [str(w.message) for w in caught_warnings if "ConvergenceWarning" in str(w.category)]

    report = {
        "nulls_verified": int(train_df.isnull().sum().sum() + val_df.isnull().sum().sum() + test_df.isnull().sum().sum()),
        "engineered_features": ENGINEERED_NUMERIC_COLS,
        "total_transformed_features": int(build_preprocessor().fit_transform(X_train).shape[1]),
        "convergence_warnings_count": len(convergence_warnings),
        "model_metrics": results,
    }

    with open(PROCESSED_DIR / "week4_feature_engineering_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== WEEK 4 FEATURE ENGINEERING & BASELINE REPORT ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_week4_experiments()