# Event-Driven Financial Signal Modeling
### Financial Project Mtech

## Overview
This project implements an automated pipeline to predict stock market reactions based on textual signals extracted from SEC EDGAR filings (10-K, 8-K) using FinBERT and XGBoost.

## Directory Structure
- `data/`: Stores raw filings and processed parquet files.
- `src/`: Source code for ingestion, NLP, and modeling.
- `notebooks/`: For experimentation.
- `logs/`: Application logs.

## 🚀 Quick Start / Run Guide

### 1. View Evaluation Metrics
To see how the model performed (Precision, Recall, Accuracy):
```powershell
Get-Content data/processed/performance_metrics.txt
```

### 2. Retrain Model (with MLflow Tracking)
To retrain the model and log a new version to the `mlruns` database:
```bash
python src/models/train_pipeline.py
```

### 3. Launch MLflow Dashboard
To visually compare model versions and experiments:
```bash
python -m mlflow ui
```
*Access at: http://localhost:5000*

### 4. Run the App
To launch the interactive signal analyzer:
```bash
python -m streamlit run src/app.py
```
*Access at: http://localhost:8501*
