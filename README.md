# Event-Driven Financial Signal Modeling

**A Multi-Modal AI Agent for analyzing SEC 8-K Filings.**

## Overiew
This project implements an autonomous pipeline to predict stock price movements based on Corporate Events (Earnings, M&A). It evolved from a statistical NLP model (FinBERT) into a **Reasoning Agent (LLM)** that reads Press Releases like a financial analyst.

## Key Capabilities
-   **Smart Ingestion**: Downloads and parses SEC 8-K filings, extracting "Exhibit 99.1" (Press Reserves).
-   **Hybrid Fusion**: Combines Text Sentiment with Market Data (Volume Shocks).
-   **LLM Reasoning**: Uses **Phi-3 Mini** (or Llama-3) to explicitly reason about "Earnings Beats".

## Documentation
-   [**Evaluation Matrix**](docs/model_evaluation_matrix.md): Compare accuracy of FinBERT vs XGBoost vs LLM.
-   [**Project History & Pivots**](docs/project_pivots_and_history.md): Why we switched from Deep Learning to LLMs.
-   [**Codebase Guide**](docs/codebase_structure.md): How the code is organized.

## Quick Start

### 1. Setup Environment
```bash
# Python 3.10+ Recommended
pip install -r requirements.txt
```
*Note: For GPU acceleration, ensure CUDA 12.1 Toolkit is installed.*

### 2. Run the LLM Analyst (Recommended)
This script runs the "Reasoning Agent" on your local data.
```bash
python src/models/run_llm_inference.py
```
*Config*: By default, runs **Phi-3 Mini** on CPU (compatible with all laptops). To enable GPU, edit `setup_llm()` in the script.

### 3. Run the Statistical Model (Legacy)
```bash
python src/models/train_pipeline.py
```

## Results
-   **Baseline**: 50.2% Accuracy.
-   **Fusion Model**: 52.4% Accuracy.
-   **Volatility Model**: **78.0% Accuracy** (New "Magnitude" Prediction).
-   **LLM Agent**: **100% Precision** (Validates "Beat" signals with high accuracy, high skip rate).
