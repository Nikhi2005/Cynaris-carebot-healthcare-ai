import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

def load_datasets():
    """Load and validate the provided CareBot synthetic datasets."""
    symptoms_df = pd.read_csv(RAW_DIR / "aiml_healthcare_symptoms.csv")
    
    with open(RAW_DIR / "aiml_labelled_samples.json", "r", encoding="utf-8") as f:
        intent_samples = pd.DataFrame(json.load(f))
        
    with open(RAW_DIR / "aiml_healthcare_test_cases.txt", "r", encoding="utf-8") as f:
        test_cases = [line.strip() for line in f if line.startswith("TEST_")]

    return symptoms_df, intent_samples, test_cases

if __name__ == "__main__":
    symptoms, intents, tests = load_datasets()
    print(f"Loaded {len(symptoms)} patient symptom records across {symptoms['Diagnosis'].nunique()} diagnoses.")
    print(f"Loaded {len(intents)} labelled intent text samples across {intents['intent'].nunique()} intents.")
    print(f"Loaded {len(tests)} validation test cases.")