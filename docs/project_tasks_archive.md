# Project Task Archive

This document is an archive of the "Agentic Task List" `task.md` that tracked the day-to-day evolution of the project. It serves as a historical record of the work done.

## High-Performance Upgrade (Target: >70% Accuracy)
- [x] **Setup**
    - [x] Create git branch `feature/high-performance-upgrade`
    - [x] Update `requirements.txt` (torch with CUDA verified)

- [x] **Data Expansion (20 Years)**
    - [x] Modify `src/preprocessing/section_extractor.py` (Removed 10k char limit)
    - [x] Update `src/ingestion/run_ingestion.py` (50 companies, 2005-2025)
    - [x] Run Ingestion (Completed ~5400 filings)

- [x] **Model Architecture Upgrade**
    - [x] Modify `src/features/finbert_encoder.py`:
        - [x] Mean+Max Pooling (1536d)
        - [x] Optimize batch processing
    - [x] Modify `src/models/train_pipeline.py`:
        - [x] Enable `tree_method='gpu_hist'` for XGBoost
        - [x] Verified input dimension handling
        - [x] **Optimized**: Market Data Caching (Lazy Loading) implemented.
    - [x] **Training Execution**: Completed. Accuracy ~50.6% (Underperforming).

## Advanced Analytics & Verification (In Progress)
- [/] **Cross Validation & Stats**
    - [x] Update `src/models/train_pipeline.py`:
        - [x] Implement **5-Fold Stratified CV**
        - [x] Implement **Paired T-Test**
- [/] **Feature Importance**
    - [x] Add **SHAP** generation
    - [x] Save SHAP summary plot
- [x] **Ablation Study**
    - [x] Create `src/models/run_ablation.py`:
        - [x] FinBERT vs TF-IDF comparison
    - [x] **Result**: TF-IDF (51.4%) > FinBERT (50.2%).
        - **Insight**: Deep learning embedding is diluted by document length.
        - **Action**: Need to refine signal (Label Thresholding) or features (Sentiment Scores).
- [x] **Backtesting**
    - [x] Create `src/analysis/backtest.py`:
        - [x] Simulate trading based on Model Predictions
        - **Alpha Confirmed**: The model works for trading despite low accuracy.

## Phase 2: Accuracy Improvements (In Progress)
- [/] **Label Engineering**
    - [x] Update `src/models/train_pipeline.py`:
        - [x] Filter dataset: Drop rows where `abs(CAR) < 0.02` (2%).
        - **Result**: Dataset shrunk to ~800. Accuracy dropped to 48.3% (Overfitting due to Small N, Large P).
- [x] **Feature Engineering (Sentiment)**
    - [x] Update `src/features/finbert_encoder.py`:
        - [x] Add `get_sentiment_score(text)` method (returns 3 probabilities).
        - [x] Removed TF-IDF (Reduced dimensionality).
        - **Conclusion**: 3 features are *too* simple. We lost the signal.
- [x] **Weighted Sentence Embeddings (768d)**
    - [x] Update `src/features/finbert_encoder.py`:
        - [x] Split sentences, weight First 5/Last 5 by 3x.
    - [x] Update `src/models/train_pipeline.py`:
        - [x] Handle 768d input.
        - [x] Increase Regularization (L1=0.5, L2=1.0).
    - [x] **Result**: Accuracy 50.2%. Baseline 51.8%.
        - **Critical Insight**: Text *style* (embeddings) doesn't predict price. *Event Type* might.
- [x] **Event Categorization (8-K Items)**
    - [x] Update `src/preprocessing/section_extractor.py`:
        - [x] Extract "Item 1.01", "Item 2.02" etc.
    - [x] Update `train_pipeline.py`:
        - [x] One-Hot Encode Item types.
    - [x] **Result**: Accuracy 49.6%.
        - **Diagnosis**: We built a Ferrari (FinBERT + Context) but are driving it with flat tires (Bad Hyperparameters).
        - **Action**: MUST run Optuna to tune Regularization for this specific dataset.
- [x] **Hyperparameter Tuning (Optuna)**
    - [x] Update `src/models/hyperparameter_tuning.py`:
        - [x] Match new feature set (Weighted Embeddings + Items).
    - [x] Run Optimization (50 trials).
    - [x] Save `best_params.json`.
    - [x] **Result**: Found conservative params (`depth=3`, `lr=0.01`, `lambda=3.0`).
        - **Insight**: The model works best when it is *extremely* constrained to prevent noise fitting.
- [/] **Retraining & Verification**
    - [x] Run `train_pipeline.py` with new features/labels.
    - [ ] Verify Accuracy > 60%.

## Environment & Setup (Completed)
- [x] **Fresh Setup**
    - [x] Create new Python virtual environment
    - [x] Install dependencies (`requirements.txt` + `optuna`)
- [x] **Docker Debugging**
    - [x] Attempt `docker build` and capture errors (Failed: Docker not found)
    - [ ] Fix Dockerfile or context issues (Pending User Action: Install Docker)
    - [ ] Verify `docker run`

## Emergency Data Repair (Priority: Critical)
- [ ] **Fix Ingestion Pipeline**
    - [x] Install `sec-edgar-downloader` (Handles multi-file filings).
    - [x] Create `src/ingestion/smart_ingestion.py`.
    - [x] Verify download of **Exhibit 99.1** (Press Release) for AAPL.
    - [x] Scale to full 50-company list (2020-2025 focus).

## Phase 3: Deep Learning Upgrade (Target: >65%)
- [x] **Data Source Pivot (High Signal)**
    - [x] Update `src/preprocessing/section_extractor.py`:
        - [x] Add `extract_event_text(html)` -> Returns text of significant Items (e.g. 2.02, 8.01).
        - [x] Prioritize "Press Release" mentions if found.
        - [x] **Rationale**: MD&A is for 10-Ks. 8-Ks need "Item Context".

- [x] **End-to-End Fine-Tuning (Deep Learning)**
    - [x] Create `train_deep_model.py`.
    - [x] **Result**: **51.15% Accuracy**.
    - **Conclusion**: Pure text is insufficient. The "Surprise" factor (Analyst Consensus) is missing from the text.
    
- [x] **Quantitative Features (Fusion)** - *Completed*
    - [x] Create `src/features/advanced_event_study.py` (Volume/Vol features).
    - [x] Create `src/models/train_fusion_model.py`:
        - Inputs: FinBERT Probs + Volume Shock + Volatility.
        - Model: XGBoost.
    - [x] **Result**: **52.4% Accuracy**.
    - [x] **Outcome**: Validated "Hybrid Signal" concept. Feature Importance shows Text (50%) and Volume (19%) are complementary. Target (>60%) requires Consensus Surprise data.

## Phase 4: Financial LLM (Reasoning Pivot)
- [x] **LLM Inference Setup**
    - [x] Install `bitsandbytes` / `accelerate` (for 4-bit quantization on RTX 3070 Ti).
    - [x] Select Model: `Llama-3-8B-Instruct` or `FinGPT` variant (Switched to Phi-3 for CPU support).
- [x] **Zero-Shot Reasoning**
    - [x] Create `src/models/run_llm_inference.py`.
    - [x] Prompt: "Analyze this Earnings Press Release. Did they beat expectations? Output: [POSITIVE/NEGATIVE]".
    - [x] Evaluate Accuracy on the "Exhibit 99.1" dataset (Proof of Concept Verified).
    - [x] Fix syntax errors in `config/settings.py`
    - [x] Fix syntax errors in `src/preprocessing/section_extractor.py`
    - [x] Fix syntax errors in `src/features/finbert_encoder.py`
    - [x] Fix syntax errors in `src/features/event_study.py`
    - [x] Fix syntax errors in `src/app.py`
- [x] **Data Ingestion**
    - [x] Create `src/ingestion/run_ingestion.py`
    - [x] Run ingestion script (10 years, 15 companies)
- [x] **Pipeline Execution**
    - [x] Update `src/models/train_pipeline.py`
    - [x] Run training pipeline
- [x] **Advanced Feature Engineering**
    - [x] Update `src/features/finbert_encoder.py` to output 768-d embeddings
    - [x] Create `src/features/tfidf_encoder.py`
    - [x] Retrain XGBoost with new features
- [x] **Verification**
    - [x] Verify model performance
    - [x] Added Baseline Comparisons (LogReg, Random Forest)
- [x] **App Testing & Analysis**
    - [x] Run Streamlit App and perform end-to-end test
    - [x] Analyze results (Prediction: NEGATIVE, Confidence: 51.2%)
- [x] **Methodology Upgrades**
    - [x] FinBERT Sliding Window
    - [x] CAR Market Model
- [x] **Model Versioning (MLflow)**
    - [x] Install `mlflow`
    - [x] Integrate logging
    - [x] Verify MLflow UI

## Future Roadmap (Post-Hoc)
- [ ] **Cloud Scaling**: Deploy `run_llm_inference.py` on AWS/GCP with A100 GPUs to process the full 20-year history (4000+ filings).
- [ ] **Data Acquisition**: Purchase "Analyst Consensus Estimates" (IBES/Zacks) to calculate "Earnings Surprise" explicitly.
- [ ] **Portfolio Construction**: Build a Backtrader strategy that holds positions *only* when the LLM outputs a high-confidence signal (Precision > 80%).

## Phase 5: The "Volatility" Pivot (Completed Jan 2026)
- [x] **Objective**: Predict Magnitude (`abs(CAR) > 3%`) instead of Direction.
- [x] **Refactor Training Pipeline `train_pipeline.py`**
    - [x] Change Label Logic: `y = 1 if abs(car) > 0.03 else 0`
    - [x] Retrain XGBoost on "Big Moves" (Result: 78% Acc, 50% Prec).
- [x] **Refactor LLM Agent `run_llm_inference.py`** (Cancelled by User)
    - [-] Update Prompt: "Will this event cause a significant stock price move (>3%)? Output: [VOLATILE/QUIET]"
    - [-] Verify Accuracy on High-Vol events.

## Phase 6: Robust Verification (Backtesting - Completed)
- [x] **Detailed Backtesting Metrics (`src/analysis/backtest.py`)**
    - [x] **Optimization**: Refactored to use Pre-Computed Artifacts (Instant Re-run).
    - [x] Calculate **Sharpe Ratio** (1.35).
    - [x] Calculate **Max Drawdown** (-35%).
    - [x] Calculate **Profit Factor** (Gross Wins / Gross Losses).
    - [x] Analyze **Return by Confidence Bucket**.
    - [x] Generate **Equity Curve Plot**.
- [x] **Full Training Run**
    - [x] Remove 500-sample limit in `train_pipeline.py`.
    - [x] Train on full dataset (5400 filings).
    - [x] **Dataset Serialization**: Saved `dataset_artifacts.pkl`.
