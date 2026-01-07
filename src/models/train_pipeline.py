import pandas as pd
import numpy as np
import joblib
import logging
import json
import sys
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.finbert_encoder import FinBertEngine
from src.features.tfidf_encoder import TfidfFeatureGenerator
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def get_metric_definitions():
    return """
================================================================================
                               METRIC DEFINITIONS
================================================================================
1. Accuracy:
   - What it is: The percentage of correct Volatility predictions.
   - Project Context: "Can we predict if the Earnings Release will cause a >3% shock?"

2. Precision (Positive Class - High Volatility):
   - What it is: Out of all the times we said "BIG MOVE COMING", did it happen?
   - Project Context: "If we buy a straddle (bet on volatility), will we win?" (Crucial for options pricing).

3. Recall (Sensitivity):
   - What it is: Out of all the actual Big Moves, how many did we catch?
   - Project Context: "Did we miss the 20% crash?"

4. F1-Score:
   - Balanced metric of Precision/Recall.

5. Confusion Matrix:
   - TN (Predicted Quiet, Actual Quiet): Saved money on premium.
   - FP (Predicted Volatile, Actual Quiet): Lost money on options premium (False Alarm).
   - FN (Predicted Quiet, Actual Volatile): Missed the boat (Risk of exposure).
   - TP (Predicted Volatile, Actual Volatile): Profitable Straddle/Protection.
================================================================================
"""

def run():
    print("Initializing Robust Training Pipeline with Baselines...")
    
    # Load Metadata
    meta_path = RAW_DIR / "metadata.csv"
    if not meta_path.exists():
        print("Metadata not found. Please run ingestion first.")
        return
        
    metadata = pd.read_csv(meta_path)
    print(f"Found {len(metadata)} filings. Starting Full Training Run...")
    # if len(metadata) > 500:
    #     metadata = metadata.sample(n=500, random_state=42)
    print(f"Processing {len(metadata)} filings.")
    
    # Initialize components
    try:
        extractor = SectionExtractor()
        nlp = FinBertEngine()
        nlp = FinBertEngine()
        # tfidf_gen = TfidfFeatureGenerator(max_features=5000) # Removed
        market = MarketAnalyzer()
    except Exception as e:
        print(f"Error initializing components: {e}")
        return
        
    # Data Collectors
    corpus = []
    bert_embeddings = []
    item_types_list = []
    targets = []
    error_details = []
    valid_rows = [] # Track metadata of successful rows
    
    print("Processing Data (Embeddings + TF-IDF)...")
    
    # --- Optimization: Check if we have cached features first ---
    # In a real repeated run, we would load from disk. 
    # For now, we rebuild to ensure freshness as per user flow.
    
    count = 0
    # Process full dataset
    for idx, row in metadata.iterrows():
        try:
            param_ticker = row['ticker']
            param_date = row['date']
            filepath = Path(row['filepath'])
            
            if not filepath.exists(): continue
                
            # 1. Read & Extract
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text: continue
                
            # 2. Target
            car = market.get_car(param_ticker, param_date)
            if car is None: continue
            
            # Label Thresholding for Volatility
            # 1 = High Volatility (|CAR| > 3%)
            # 0 = Low Volatility (Noise)
            if abs(car) > 0.03:
                label = 1
            else:
                label = 0
            
            # Note: We NO LONGER skip small moves. We want to predict "Is it small or big?"
            # So we include everything where we have data.
            
            # 3. Features
            emb = nlp.get_embeddings(mda_text)
            
            # 4. Item Types (Context)
            # We extract from the raw HTML or cleaned text
            items = extractor.extract_item_types(extractor.clean_html(raw_html))
            if not items: items = ['UNKNOWN'] # Fallback
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            item_types_list.append(items)
            targets.append(label)
            valid_rows.append(row) # Save valid metadata
            
            count += 1
            if count % 50 == 0:
                print(f"Processed {count} filings...")
            
        except Exception as e:
            # print(f"Error processing filing {idx}: {e}")
            error_details.append({
                "ticker": row.get('ticker', 'UNKNOWN'),
                "date": row.get('date', 'UNKNOWN'),
                "error": str(e)
            })
            continue
            
    if not targets:
        print("No valid data points.")
        return

    # Save Error Report
    if error_details:
        err_df = pd.DataFrame(error_details)
        err_path = PROCESSED_DIR / "processing_errors.csv"
        err_df.to_csv(err_path, index=False)
        print(f"Logged {len(err_df)} processing errors to {err_path}")

    print("Generating Feature Matrix (Embeddings + Item Context)...")
    
    # 1. Text Features (768d)
    X_bert = np.array(bert_embeddings)
    
    # 2. Context Features (One-Hot Inter-Types)
    mlb = MultiLabelBinarizer()
    X_items = mlb.fit_transform(item_types_list)
    print(f"Found {len(mlb.classes_)} unique 8-K Item types: {mlb.classes_}")
    
    # 3. Combine
    X = np.hstack([X_bert, X_items])
    y = np.array(targets)
    df_valid = pd.DataFrame(valid_rows).reset_index(drop=True)
    
    print(f"Dataset Shape: {X.shape} (768 Text + {X_items.shape[1]} Context)")
    
    # Save Dataset Artifacts for Backtesting (Crucial for Speed/Consistency)
    dataset_artifacts = {
        "X": X,
        "y": y,
        "df_valid": df_valid,
        "mlb_classes": mlb.classes_
    }
    joblib.dump(dataset_artifacts, "src/models/dataset_artifacts.pkl")
    print("Saved Dataset Artifacts (X, y, df, classes) to src/models/dataset_artifacts.pkl")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Load Best Params if available
    xgboost_params = {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'n_jobs': -1,
        'device': 'cuda',
        'tree_method': 'hist',
        'reg_alpha': 0.5,  # L1 Regularization (Heavier)
        'reg_lambda': 1.0  # L2 Regularization (Standard)
    }
    
    best_params_path = Path("src/models/best_params.json")
    if best_params_path.exists():
        print(f"Loading tuned parameters from {best_params_path}")
        with open(best_params_path, 'r') as f:
            tuned_params = json.load(f)
        xgboost_params.update(tuned_params)
    else:
        print("Using default parameters (Tuning not run yet).")

    # --- DEFINE MODELS ---
    models = {
        "Baseline: Logistic Regression": LogisticRegression(max_iter=1000),
        "Baseline: Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10),
        "Proposed: XGBoost (FinBERT+TFIDF)": XGBClassifier(**xgboost_params)
    }
    
    results = []
    report_buffer = []
    
    report_buffer.append(get_metric_definitions())
    report_buffer.append("\n================================================================================")
    report_buffer.append("                               MODEL COMPARISON RESULTS")
    report_buffer.append("================================================================================\n")
    
    print("\nTraining Models...")
    
    # MLflow Logging
    # MLflow Logging
    import mlflow
    import mlflow.sklearn
    import mlflow.xgboost
    
    mlflow.set_experiment("EventDriven_Financial_Signal")
    
    # Storage for statistical tests
    model_cv_scores = {}

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            # Log Parameters
            mlflow.log_param("model_type", name)
            if "XGBoost" in name:
                mlflow.log_params(model.get_params())
            
            print(f"Training {name} (5-Fold CV)...")
            
            # --- Cross-Validation ---
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            model_cv_scores[name] = cv_scores
            
            # Train on full training set for final evaluation
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            
            # Metrics
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            cm = confusion_matrix(y_test, preds)
            
            # Log Metrics
            mlflow.log_metrics({
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "cv_mean_acc": cv_scores.mean()
            })
            
            # Log Model Artifact
            try:
                if "XGBoost" in name:
                    mlflow.xgboost.log_model(model, "model")
                else:
                    mlflow.sklearn.log_model(model, "model")
            except Exception as e:
                print(f"Warning: Could not log model to MLflow: {e}")
            
            results.append({
                "Model": name, 
                "Accuracy": acc, 
                "CV Mean": cv_scores.mean(),
                "CV Std": cv_scores.std(),
                "Precision": prec, 
                "Recall": rec, 
                "F1": f1
            })
            
            # Add to Report
            report_buffer.append(f"Model: {name}")
            report_buffer.append("-" * 30)
            report_buffer.append(f"Accuracy : {acc:.2%} (CV Mean: {cv_scores.mean():.2%})")
            report_buffer.append(f"Precision: {prec:.2%}")
            report_buffer.append(f"Recall   : {rec:.2%}")
            report_buffer.append(f"F1 Score : {f1:.2%}")
            report_buffer.append("\nConfusion Matrix:")
            report_buffer.append(str(cm))
            report_buffer.append("\n" + classification_report(y_test, preds))
            report_buffer.append("\n" + "="*50 + "\n")
            
            # --- SHAP Analysis (XGBoost Only) ---
            if "XGBoost" in name:
                joblib.dump(model, 'src/models/xgboost_model.pkl')
                try:
                    print("Generating SHAP plots...")
                    explainer = shap.TreeExplainer(model)
                    # Use a sample of test data for SHAP to avoid OOM
                    shap_values = explainer.shap_values(X_test[:100]) 
                    
                    plt.figure()
                    shap.summary_plot(shap_values, X_test[:100], show=False)
                    shap_path = PROCESSED_DIR / "shap_summary.png"
                    plt.savefig(shap_path)
                    plt.close()
                    mlflow.log_artifact(str(shap_path))
                    print(f"SHAP summary saved to {shap_path}")
                except Exception as e:
                    print(f"SHAP generation failed: {e}")

    # --- Statistical Significance (Paired T-Test) ---
    if "Proposed: XGBoost (FinBERT+TFIDF)" in model_cv_scores and "Baseline: Random Forest" in model_cv_scores:
        xgb_scores = model_cv_scores["Proposed: XGBoost (FinBERT+TFIDF)"]
        rf_scores = model_cv_scores["Baseline: Random Forest"]
        t_stat, p_val = ttest_rel(xgb_scores, rf_scores)
        
        sig_msg = f"\nStatistical Significance (XGBoost vs RF):\nT-Statistic: {t_stat:.4f}\nP-Value: {p_val:.4f}"
        if p_val < 0.05:
            sig_msg += "\nRESULT: Significant Improvement (p < 0.05)"
        else:
            sig_msg += "\nRESULT: Not Statistically Significant (p >= 0.05)"
            
        print(sig_msg)
        report_buffer.append(sig_msg)

    # Summary Table
    df_results = pd.DataFrame(results).set_index("Model")
    report_buffer.append("SUMMARY COMPARISON TABLE")
    report_buffer.append(df_results.to_markdown())
    
    # Save Report
    out_path = PROCESSED_DIR / "performance_metrics.txt"
    with open(out_path, "w") as f:
        f.write("\n".join(report_buffer))
        
    print(f"\nTraining Complete. Full Report saved to: {out_path}")
    print("\nSummary:")
    print(df_results)

if __name__ == "__main__":
    run()