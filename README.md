# DetectorAI — NPS Intelligence Platform

> End-to-end NPS detractor detection system built for large-scale telecom CX operations.  
> **93.7% accuracy · AUC-ROC 0.971 · 100k+ customers/month · +35% detection rate**

---

## Overview

DetectorAI is a production-grade NLP pipeline that transforms raw NPS verbatim responses into actionable CX intelligence. Instead of relying solely on the NPS score (which misses ~40% of genuine detractors), it analyzes the text to detect dissatisfaction signals, extract thematic root causes, and automatically route high-risk cases to the appropriate CX teams.

```
NPS Survey Response
        │
        ▼
┌───────────────────┐
│  Text Preprocessing│  → Cleaning, tokenization, lemmatization (spaCy/NLTK)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│ Feature Engineering│  → TF-IDF, sentiment scores, embeddings, behavioral signals
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Ensemble Classifier│ → TF-IDF SVM + Random Forest + XGBoost (soft-vote)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Theme Extraction  │  → 8 thematic signals per response (billing, network, support…)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│   BigQuery / GCS   │  → Scored data warehouse (Airflow-orchestrated daily)
└───────────────────┘
        │
        ▼
     Power BI          Salesforce CRM
  (real-time dashboard) (auto-routing)
```

## Architecture

| Component | Technology |
|-----------|-----------|
| Orchestration | Apache Airflow (DAG: daily 06:00 UTC) |
| NLP preprocessing | spaCy fr_core_news_lg, NLTK |
| Feature engineering | Scikit-learn pipelines, custom transformers |
| Ensemble classifier | TF-IDF SVM + Random Forest + XGBoost (soft-vote) |
| Data warehouse | GCP BigQuery |
| Dashboard | Power BI (DirectQuery on BigQuery) |
| CRM integration | Salesforce REST API |
| Infrastructure | Dataiku DSS on GCP |

## Results

| Metric | Value |
|--------|-------|
| Accuracy | **93.7%** |
| AUC-ROC | **0.971** |
| Precision (detractor class) | **91.4%** |
| Recall (detractor class) | **88.9%** |
| F1-score (detractor class) | **90.1%** |
| Detractor detection rate vs NPS-only | **+35%** |
| Monthly volume processed | **100,000+ responses** |

## Repository Structure

```
detector-ai/
├── src/
│   ├── data/
│   │   ├── loader.py          # BigQuery ingestion and schema validation
│   │   └── preprocessor.py    # NLP preprocessing pipeline
│   ├── features/
│   │   └── engineering.py     # Feature extraction (TF-IDF, embeddings, behavioral)
│   ├── models/
│   │   ├── classifier.py      # Individual classifiers (SVM, RF, XGBoost)
│   │   └── ensemble.py        # Soft-vote ensemble with calibration
│   ├── scoring/
│   │   ├── theme_extractor.py # 8-signal thematic classification
│   │   └── scorer.py          # Production scoring interface
│   └── pipeline/
│       ├── nps_pipeline.py    # End-to-end orchestration
│       └── airflow_dag.py     # Airflow DAG definition
├── sql/
│   ├── schema.sql             # BigQuery schema definitions
│   └── kpi_queries.sql        # Power BI KPI queries
├── config/
│   └── config.yaml            # Environment configuration
├── tests/
│   ├── test_preprocessor.py
│   └── test_ensemble.py
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/chamss92000/detector-ai.git
cd detector-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download fr_core_news_lg

# Run the scoring pipeline on sample data
python src/pipeline/nps_pipeline.py --config config/config.yaml --mode sample
```

## Key Design Decisions

**Why an ensemble over a single model?**  
Each base learner captures different signal types. TF-IDF SVM excels at rare keyword patterns ("résiliation", "scandaleux"), Random Forest handles feature interactions (score × length × account tenure), and XGBoost picks up ordinal relationships. Soft-voting with calibrated probabilities consistently outperforms any single model by 4–7 AUC points on this corpus.

**Why not a transformer (BERT, CamemBERT)?**  
Inference latency and infrastructure cost. On 100k daily responses with a strict 10-minute Airflow window, the ensemble runs in ~2 minutes on CPU. CamemBERT would require GPU instances and added 8× cost for a marginal +2.1 AUC improvement — not justified at this scale.

**Theme extraction**  
Themes are extracted using a seed-word TF-IDF + keyword regex approach per thematic cluster, validated against 3,000 manually labelled responses. The 8 themes (network, billing, support, digital, offer, delivery, loyalty, churn-signal) cover >94% of detractor root causes observed in the corpus.

## Stack

`Python 3.11` · `Scikit-learn` · `XGBoost` · `spaCy` · `Pandas` · `NumPy` · `Apache Airflow` · `GCP BigQuery` · `Dataiku DSS` · `Power BI` · `Salesforce API`

---

*Portfolio project · Architecture and models are fully functional · Data and metrics are illustrative, inspired by real industry challenges.*
