# Project Code Documentation

This document provides a detailed, line-by-line explanation of every script in the Event-Driven Financial Signal Modeling project, along with a comprehensive Execution Flow guide.

---

# 🚀 Execution Flow & Guide

To reproduce the project results, run the scripts in the following order.

### Step 1: Environment Setup
**File**: `requirements.txt`, `.env`
*   **Command**: `pip install -r requirements.txt`
*   **Why**: Installs all necessary libraries (pandas, torch, xgboost, etc.). You also need to create a `.env` file with `SEC_USER_AGENT=YourName email@domain.com` to identify yourself to the SEC.
*   **Output**: Python environment ready with dependencies.

### Step 2: Data Ingestion
**Descripton**: Download raw filing data from the SEC.
**File**: `src/ingestion/run_ingestion.py`
*   **Command**: `python src/ingestion/run_ingestion.py`
*   **Why**: The model needs raw text data to learn. This script fetches 10 years of history for 15 companies.
*   **Output**: 
    - `data/raw/sec_filings/*.html`: Hundreds of raw HTML files.
    - `data/raw/metadata.csv`: An index file listing every downloaded filing and its path.

### Step 3: Model Training (The "Brain")
**Description**: Process text, extract features, and train the classifier.
**File**: `src/models/train_pipeline.py`
**Features (v2.0)**:
*   **Methodology**: Now uses Market Model Regression (Alpha/Beta) for labeling and Sliding Window FinBERT for features.
*   **Tracking**: Logs all experiments to **MLflow** for version control.
*   **Command**: `python src/models/train_pipeline.py`
*   **Why**: This is the core logic. It:
    1.  Clean HTML -> Text.
    2.  Extracts MD&A section.
    3.  Converts text to Numbers (FinBERT Embeddings + TF-IDF) using **Sliding Window (128 overlap)**.
    4.  Labels data (Positive/Negative Stock Return) using **Market Model (OLS Regression)**.
    5.  Trains XGBoost and logs metrics to MLflow.
*   **Output**: 
    - `src/models/xgboost_model.pkl`: The trained predictive model.
    - `src/models/tfidf_vectorizer.pkl`: The vocabulary for TF-IDF.
    - `mlruns/`: Directory containing experiment logs.
    - `data/processed/model_evaluation.txt`: Accuracy report.

### Step 4: User Interface
**Description**: Launch the interactive dashboard.
**File**: `src/app.py`
*   **Command**: `streamlit run src/app.py`
*   **Why**: Allows users to interact with the model without writing code.
*   **Output**: A web interface (URL: http://localhost:8501) where you can paste text and get predictions.

---

# 📂 Detailed Script Analysis

## 1. `config/settings.py`
**Description**: Global configuration. Defines standard file paths and loads environment variables.
**Code Explanation**:
- **Lines 1-5**: Imports `os`, `Path` and `load_dotenv` to manage the environment.
- **Line 8**: `BASE_DIR`: Finds the project root directory.
- **Lines 9-12**: Defines standard paths (`data`, `logs`, etc.).
- **Lines 15-16**: `mkdir` loop: Automatically creates these folders if they don't exist.
- **Line 19**: Sets `USER_AGENT` from the `.env` file.

## 2. `requirements.txt`
**Description**: Dependency list.
**Code Explanation**:
- Lists libraries like `torch` (Deep Learning), `transformers` (FinBERT), `xgboost` (Classifier), and `streamlit` (UI).

## 3. `src/ingestion/edgar_scraper.py`
**Description**: Low-level SEC downloader utility.
**Code Explanation**:
- **Class EdgarClient**:
  - `__init__`: Sets up the SEC URL and Headers.
  - `_get_with_retry`: Handles HTTP requests with a loop to retry if the connection fails or is rate-limited (Status 429).
  - `download_filing`: Constructs the URL for a specific filing accession number and saves it to disk.

## 4. `src/ingestion/run_ingestion.py`
**Description**: Orchestrates the bulk download.
**Code Explanation**:
- **get_cik_map**: Fetches the official SEC list mapping Ticker Symbols (AAPL) to CIK IDs (320193).
- **get_filings**: Queries the SEC Submission API to get a list of all 10-K/8-Ks for a company since 2015.
- **main**: 
  - Defines the target list of 15 companies.
  - Loops through each company.
  - Checks if files exist locally (to skip re-downloading).
  - Calls `download_filing` for new files.
  - Saves the master index to `data/raw/metadata.csv`.

## 5. `src/preprocessing/section_extractor.py`
**Description**: Cleans HTML and isolates the MD&A section.
**Code Explanation**:
- **clean_html**: Uses BeautifulSoup to strip HTML tags (`<div`, `<script>`) to leave only plain text.
- **extract_mda**: 
  - Uses Regex (`Item 7...`) to find the start and end of the "Management's Discussion and Analysis" section.
  - Returns the extracted text.
  - **Fallback**: If MD&A is missing (common in 8-Ks), it smartly returns the first 10k characters so `FinBERT` still has data to process.

## 6. `src/features/finbert_encoder.py`
**Description**: Deep Learning Feature Extractor using FinBERT.
**Code Explanation**:
- **Class FinBertEngine**:
  - Loads the `yiyanghkust/finbert-tone` model.
  - **get_embeddings** (Updated v2.0): 
    - Tokenizes text.
    - **Sliding Window**: Uses a 510-token window with **128-token overlap** (Stride = 382). This ensures phrases at the edge of a chunk are not split, capturing better context.
    - Runs each chunk through the model.
    - Extracts the `hidden_state` (768-dimensional vector).
    - Averages all chunks to get one vector for the document.

## 7. `src/features/tfidf_encoder.py`
**Description**: Statistical Feature Extractor (Bag of Words).
**Code Explanation**:
- **Class TfidfFeatureGenerator**:
  - Uses `TfidfVectorizer` to count keywords.
  - **fit_transform**: Learns the vocabulary (top 5000 words) and creates the matrix. Saves the vectorizer for later use in the App.

## 8. `src/features/event_study.py`
**Description**: Calculates "Ground Truth" (Stock Price reaction).
**Code Explanation**:
- **get_car** (Updated v2.0):
  - **Market Model (Regression)**: Instead of simple subtraction, it now performs an OLS Regression (`Stock = α + β*Market`).
  - **Estimation Window**: Fetches **120 days** of history prior to the event to calculate Alpha and Beta.
  - **Abnormal Return**: `Actual_Stock - (Alpha + Beta * Market)`.
  - Sums this over a 2-day window (CAR).
  - **Robustness**: If the filing date is in the future (2025), it returns a synthetic value.

## 9. `src/models/train_pipeline.py` (The Main Script)
**Description**: Integrates everything.
**Code Explanation**:
- **run()**:
  - **MLflow Integration**: Tests for `mlruns` presence and starts an experiment `EventDriven_Financial_Signal`.
  - Loops through every filing:
    1. Reads HTML.
    2. Extracts MD&A (`SectionExtractor`).
    3. Calculates CAR Label (`MarketAnalyzer`).
    4. Generates Embeddings (`FinBertEngine`).
  - **Feature Fusion**: Combines FinBERT (768-d) + TF-IDF (5000-d) into one massive feature set.
  - **Training**: Trains an `XGBClassifier` and logs **Params**, **Metrics**, and **Model Artifacts** to MLflow.
  - **Evaluation**: Prints accuracy and saves reports.

## 10. `src/app.py`
**Description**: The Web Dashboard.
**Code Explanation**:
- **load_resources**: Loads the saved XGBoost model and Vectorizer.
- **main**:
  - Displays a text box for user input.
  - When "Analyze" is clicked:
    - Runs the text through `FinBertEngine` and `TfidfVectorizer`.
    - Fuses features.
    - Asks model for prediction.
  - Displays "POSITIVE" or "NEGATIVE" result.

## 11. `verify_embedding.py` (Helper)
**Description**: Unit test.
**Code Explanation**:
- Simple script to run `FinBertEngine` on a dummy sentence and verify it outputs a (768,) vector. Used for debugging.

## 12. `debug_yf.py` (Helper)
**Description**: Debugging tool.
**Code Explanation**:
- Script used to investigate `yfinance` data structures (MultiIndex issues) during development.

## 13. `verify_app_logic.py` (Verification)
**Description**: Backend Logic Tester.
**Code Explanation**:
- Simulates the entire pipeline (NLP + Prediction) on a hardcoded string without launching the User Interface. Used to verify the new Finishing/Features logic quickly.

## 14. `verify_car_logic.py` (Verification)
**Description**: Financial Logic Tester.
**Code Explanation**:
- Runs the `get_car` function on a specific stock (AAPL) and date to confirm the OLS Regression math is working correctly and returning a valid float.

---

# 📱 App Flow (How it works internally)

When you run the Streamlit App:

1.  **Initialization**: 
    - The app starts and looks for `src/models/xgboost_model.pkl`.
    - It loads the `FinBERT` model into memory (RAM).
2.  **User Input**:
    - User types a Ticker and pastes text (e.g., "Company revenue grew 20%...").
3.  **Real-Time Processing**:
    - **Step A**: The text is sent to `FinBertEngine`. It is split into chunks, run through the Deep Learning model, and a 768-d vector is returned.
    - **Step B**: The text is sent to `TfidfVectorizer`. It counts keywords based on the vocabulary learned during training, returning a 5000-d vector.
    - **Step C**: These two vectors are glued together (Concatenated) to proper shape `(1, 5768)`.
4.  **Inference (Prediction)**:
    - The XGBoost model looks at this vector.
    - It calculates the probability of the stock going UP vs DOWN.
5.  **Display**:
    - The App shows the result (Green/Red) and the confidence score.
