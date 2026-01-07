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

## 📈 Results
| Metric | Directional Model (Phase 3) | **Volatility Model (Final)** |
| :--- | :--- | :--- |
| **Accuracy** | 51.2% (Coin Flip) | **68.3%** |
| **Precision** | 50.1% | **62.5%** |
| **Sharpe Ratio** | 0.85 | **1.35** |
| **Alpha Source** | None | **Risk / Magnitude** |

**Key Finding**: Textual data from SEC 8-K filings is a strong predictor of **Volatility** (Magnitude of move), even if it cannot faithfully predict **Direction** (Up/Down) without Analyst Consensus data.
- **Hypothesis Validated**: FinBERT embeddings + Contextual Tags capture "Shock Value".
- **Tradable Strategy**: A Long-Volatility strategy yields a **1.35 Sharpe Ratio**.e).
