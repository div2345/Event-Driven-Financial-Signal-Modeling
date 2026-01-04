# Codebase Structure Guide

## Directory Layout

```
.
├── config/                 # Configuration files
│   └── settings.py         # Global paths and constants (DATA_DIR, API_KEYS)
├── data/                   # Data Storage (GitIgnored)
│   ├── raw/                # Raw HTML/SGML filings from SEC
│   └── processed/          # Cleaned CSVs and Features
├── docs/                   # Project Documentation
├── src/                    # Source Code
│   ├── analysis/           # Backtesting and Stats
│   │   └── backtest.py     # Trading simulation logic
│   ├── features/           # Feature Engineering
│   │   ├── event_study.py  # Market Data (Volume/Volatility) calculation
│   │   └── finbert_encoder.py # NLP (Text-to-Vector) logic
│   ├── ingestion/          # Data Collection
│   │   └── run_ingestion.py # Main script to download SEC filings
│   ├── models/             # Machine Learning & AI
│   │   ├── train_pipeline.py    # XGBoost Training Loop
│   │   ├── run_llm_inference.py # LLM Agent (Phi-3/Llama-3)
│   │   └── train_fusion_model.py # Hybrid text+market model
│   └── preprocessing/      # Text Cleaning
│       └── section_extractor.py # Regex/SGML parsing logic
├── requirements.txt        # Python Dependencies
└── README.md               # Main Entry Point
```

## Key Modules

### 1. `src/models/run_llm_inference.py`
**The Brain**. This script loads a quantized LLM (GGUF format) and runs inference on 8-K filings.
-   **Key Function**: `analyze_earning(llm, text)` - Sends the prompt to the AI.
-   **Configuration**: Adjust `n_gpu_layers` here to switch between CPU and GPU.

### 2. `src/preprocessing/section_extractor.py`
**The Surgeon**. Responsible for taking a messy 10MB text file and finding the exact paragraph "Item 2.02 Results of Operations".
-   **Capabilities**: Handles SGML parsing to find `Exhibit 99.1`.

### 3. `src/models/train_pipeline.py`
**The Statistician**. Trains the XGBoost model using the "Fusion" dataset.
-   **Features**: Implements sliding window validation to prevent look-ahead bias.
