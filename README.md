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