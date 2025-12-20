# Event-Driven Financial Signal Modeling
### Financial Project Mtech

## Overview
This project implements an automated pipeline to predict stock market reactions based on textual signals extracted from SEC EDGAR filings (10-K, 8-K) using FinBERT and XGBoost.

## Directory Structure
- `data/`: Stores raw filings and processed parquet files.
- `src/`: Source code for ingestion, NLP, and modeling.
- `notebooks/`: For experimentation.
- `logs/`: Application logs.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Configure `.env` with your User-Agent.
3. Run pipeline: `python src/models/train_pipeline.py`
4. Run dashboard: `streamlit run src/app.py`
