# Implementation Plan - Hyperparameter Tuning (Optuna)

## Goal
Implement automated hyperparameter optimization using Optuna to address dissertation feedback.

## Changes

### 1. `requirements.txt`
- Add `optuna`

### 2. `src/models/hyperparameter_tuning.py` [NEW]
- Create a dedicated script separate from `train_pipeline.py`.
- **Objective Function**:
    - Load data (Embeddings + TF-IDF).
    - Suggest Parameters:
        - `max_depth` (3-15)
        - `learning_rate` (0.01-0.3)
        - `n_estimators` (50-300)
        - `subsample` (0.5-1.0)
    - Train XGBoost with these params.
    - Return `accuracy` or `f1_score`.
- **Optimization Loop**:
    - Run 50-100 trials.
    - Use `TPESampler` (Tree-structured Parzen Estimator).
- **Output**:
    - Build a study.
    - Print best parameters.
    - Save best params to `stats.json` or similar.

### 3. `src/models/train_pipeline.py` [MODIFY]
- Update it to optionally LOAD best parameters if they exist, instead of hardcoding.

## Verification
- Run a "Smoke Test" (1-2 trials) locally to ensure it doesn't crash.
- User will run full optimization on GPU laptop.
