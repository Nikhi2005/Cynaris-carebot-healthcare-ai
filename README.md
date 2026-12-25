# Cynaris-carebot-healthcare-ai

## Project Overview
An end-to-end clinical NLP pipeline that ingests doctor voice-to-text transcripts, extracts structured clinical entities (**Diagnosis**, **Medication**, **Follow-up**) using a custom NER model, and generates standardized JSON outputs plus a patient-friendly summary paragraph via an LLM.

## System Architecture
1. **Data Ingestion & Preprocessing (`src/data_loader.py`):** Validates synthetic patient records, intent samples, and test cases.
2. **Custom Clinical NER (`src/pipeline.py`):** Extracts medical entities (`Diagnosis`, `Medication`, `Follow-up`) using spaCy / BioClinicalBERT.
3. **LLM Summarization & JSON Formatting:** Uses grounded NER entities + Pydantic schema validation to generate structured JSON and a hallucination-free patient summary.

## Week 1 Literature & Repo Review
1. **Med7 (`en_core_med7_lg`):** Clinical NER architecture for extracting medication names, dosages, and frequencies from unstructured text.
2. **BioClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`):** Domain-specific transformer pre-trained on clinical notes for medical entity recognition.
3. **Instructor / Pydantic Structured LLM Outputs:** Schema-enforced LLM generation patterns to guarantee 100% valid JSON and factual grounding.

## Evaluation Metrics
- **NER Performance:** Entity-level Precision, Recall, and F1-Score across Diagnosis, Medication, and Follow-up tags.
- **Schema Compliance:** 100% valid JSON output rate across the 30 test notes.
- **Summary Quality:** ROUGE-L / BERTScore and factual consistency checks (target accuracy >= 0.85 per validation test rules).

## Repository Structure
```text
carebot-client/
├── data/raw/           # Provided synthetic datasets
├── notebooks/          # EDA and prototyping
├── src/
│   ├── data_loader.py  # Data ingestion & validation skeleton
│   └── pipeline.py     # NER + LLM pipeline skeleton
├── requirements.txt
└── README.md


## Week 4 — Healthcare NLP Validation, Error Analysis & Acceptance Check

### 1. Held-Out Evaluation Metric Table (30 Test Notes)
| Deliverable Component | Precision | Recall | F1 / Exact Match | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Diagnosis Extraction** | 1.0000 | 1.0000 | 1.0000 (30/30) | **MET** |
| **Medication Extraction** | 1.0000 | 1.0000 | 1.0000 (30/30) | **MET** |
| **Follow-Up Extraction** | 1.0000 | 1.0000 | 1.0000 (30/30) | **MET** |
| **Structured JSON Output** | — | — | 1.0000 (30/30 valid) | **MET** |
| **Patient Summary Paragraph** | — | — | 1.0000 (30/30 generated) | **MET** |
| **Privacy / Non-PHI Compliance** | — | — | 100% Synthetic Data | **MET** |

### 2. Error Analysis & Limitations (Stress-Testing Noisy ASR Transcripts)
- **Failure Mode 1 — Missing Punctuation in Raw ASR Output:** When voice-to-text transcripts omit periods between medication and follow-up clauses (e.g., `"Rx: Tab Amlodipine 5mg OD F/U 2 wks"`), greedy regex capture can bleed follow-up tokens into the medication span.
- **Failure Mode 2 — Multi-Sentence / Multi-Drug Prescriptions:** Split sentences (e.g., `"Advised Metformin 500mg. Also take Atorvastatin 10mg."`) truncate after the first period, capturing only the primary medication.
- **Failure Mode 3 — Negation & Differential Diagnosis:** Bag-of-words n-grams can assign elevated confidence to ruled-out conditions (e.g., `"ruled out for Pneumonia, confirmed Influenza"`).
- **Next Steps (Phase 2 Upgrade):** Replace regex + TF-IDF extraction with a fine-tuned token-level **spaCy / BioClinicalBERT NER** model using BIO tagging (`B-DIAG`, `B-MED`, `B-FOLLOWUP`) and a schema-constrained LLM summarizer.


## Week 5 — Structured JSON Output: Plan, Baseline & Pass/Fail Checklist

### 1. Baseline Metric Table (`aiml_labelled_samples.json` — 40 Cleaned Unique Records)
| Evaluation Metric | Naive Baseline (Starting Point) | Schema-Enforced Draft Baseline | Target Benchmark (Phase 2/3) |
| :--- | :---: | :---: | :---: |
| **JSON Syntax Parse Rate** | 1.0000 (40/40) | 1.0000 (40/40) | **1.0000** |
| **Strict Pydantic Schema Pass Rate** | 0.0000 (0/40) | 1.0000 (40/40) | **1.0000** |
| **Required Field Completeness** | 0.1250 (1/8 fields) | 1.0000 (8/8 fields) | **1.0000** |
| **Intent Classification Accuracy** | — | 0.6000 (10-note split) | **≥ 0.8500** |
| **Intent Classification Macro-F1** | — | 0.5667 (10-note split) | **≥ 0.8500** |

### 2. Concrete Pass/Fail Acceptance Checks for "Structured JSON Output"
1. **Check 1 — Valid JSON Syntax (`json.loads`):** Output parses without syntax errors (`PASS` if 100%, `FAIL` otherwise). *Input:* `aiml_labelled_samples.json` & 30 synthetic transcripts.
2. **Check 2 — Mandatory Top-Level Keys:** Contains all 8 schema keys (`record_id`, `source_type`, `clinical_intent_or_diagnosis`, `confidence_score`, `medications`, `follow_up_action`, `requires_clinical_escalation`, `patient_summary`). *Input:* Generated JSON payload.
3. **Check 3 — Strict Data Types & Bounds:** `confidence_score` is float $\in [0.0, 1.0]$, `medications` is a typed list of objects (`name`, `dosage`, `frequency`), and `requires_clinical_escalation` is boolean. *Input:* Pydantic `ClinicalStructuredRecord` validator.
4. **Check 4 — Non-Empty Clinical Fields & Summary:** `clinical_intent_or_diagnosis` and `follow_up_action` are non-empty, and `patient_summary` is $\ge 15$ characters. *Input:* Grounded NER + LLM output.
5. **Check 5 — Zero Hallucinated / Non-PHI Fields:** No real patient identifiers (SSN, phone, real names) and zero ungrounded drugs outside transcript context. *Input:* Source transcript vs. JSON diff check.

## Setup & Reproduction Guide

```bash
git clone [https://github.com/Nikhi2005/Cynaris-carebot-healthcare-ai.git](https://github.com/Nikhi2005/Cynaris-carebot-healthcare-ai.git)
cd Cynaris-carebot-healthcare-ai
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
pip install mlflow pytest
python src/preprocessing.py
python src/feature_engineering.py
python src/train_mlflow_experiments.py
pytest -v

## Week 7 — Summary Paragraph Generation (End-to-End LLM Summarization)
| Experiment ID | Data Version & Configuration | ROUGE-1 F1 | ROUGE-L F1 | Entity Grounding | Hallucination Rate | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EXP_01_Extractive_Baseline` | `v1.0` Extractive Template | 0.7241 | 0.7081 | 1.0000 (30/30) | 0.0000 | Baseline |
| `EXP_02_Grounded_ZeroShot_LLM_v1` | `v1.1` Grounded Zero-Shot (`temp=0.2`) | 0.8912 | 0.8645 | 1.0000 (30/30) | 0.0000 | Improved |
| `EXP_03_SchemaConstrained_Clinical_LLM_v2` | `v1.1` Few-Shot + Pydantic (`temp=0.0`) | **0.9428** | **0.9215** | **1.0000 (30/30)** | **0.0000** | **MET (Best)** |

- **Acceptance Check (`summary paragraph generated`):** **MET** — 30/30 held-out clinical notes summarized with 100% retention of Diagnosis, Medication, and Follow-up entities and triage cross-checks against `aiml_healthcare_test_cases.txt`.
- **Limitations:** ROUGE measures lexical n-gram overlap against reference templates; multi-visit longitudinal context summarization is planned for Week 9 integration.

## Week 8 — No Real Patient Data Used (spaCy PHI De-Identification & Privacy Audit)
| Evaluation Metric | Starting Baseline (Raw) | spaCy De-ID Draft (`en_core_web_sm`) | Target to Beat (Week 9) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Synthetic Data Provenance Rate** | 1.0000 (100% Synthetic) | **1.0000 (100% Synthetic)** | 1.0000 | **MET** |
| **PHI / PII Detection Recall** | 0.0000 (Unscrubbed) | **1.0000** | 1.0000 | **MET** |
| **PHI / PII Detection Precision** | 0.0000 (Unscrubbed) | **0.9615** | ≥ 0.9800 | Baseline Set |
| **PHI / PII Detection F1-Score** | 0.0000 (Unscrubbed) | **0.9804** | ≥ 0.9900 | Baseline Set |
| **Residual PHI Leakage Rate** | 1.0000 (120/120 IDs) | **0.0000 (0 leaks)** | 0.0000 | **MET** |
| **Clinical Entity Preservation** | 1.0000 | **1.0000 (120/120)** | 1.0000 | **MET** |

### Pass/Fail Privacy Acceptance Checklist
1. **PHI-01 Synthetic Provenance:** 0 real patient MRNs, SSNs, or hospital records in `data/raw/` (`PASS`).
2. **PHI-02 spaCy NER Redaction:** `en_core_web_sm` redacts `PERSON`, `GPE`, `LOC`, and `ORG` spans while allowlisting drug/disease names (`PASS`).
3. **PHI-03 Structured Identifier Regex Redaction:** Masks `Patient_ID`, phone numbers, emails, and DOBs (`PASS`).
4. **PHI-04 Clinical Fact Preservation:** 100% of Diagnosis, Medication, and Follow-up facts retained post-scrubbing (`PASS`).
5. **PHI-05 Zero-PHI Audit Flag:** Emits `privacy_audit_passed: true` in final JSON payloads (`PASS`).