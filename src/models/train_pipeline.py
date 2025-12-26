import pandas as pd
import numpy as np
import joblib
import logging
import sys
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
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
   - What it is: The percentage of correct predictions (both UP and DOWN).
   - Project Context: "How often is our model right about the stock direction?"

2. Precision (Positive Class - Stock UP):
   - What it is: Out of all the times the model predicted "UP", how many were actually UP?
   - Project Context: "If the model says BUY, how confident can we be?" (Crucial for avoiding bad trades).

3. Recall (Sensitivity):
   - What it is: Out of all the actual "UP" moves in the market, how many did the model catch?
   - Project Context: "Did we miss any big rallies?"

4. F1-Score:
   - What it is: The harmonic mean of Precision and Recall.
   - Project Context: A balanced view. Useful if the market is bearish (mostly DOWN) and we don't want a model that just guesses DOWN all the time.

5. Confusion Matrix:
   - [TN, FP]
   - [FN, TP]
   - TN (True Negative): Predicted DOWN, Actual DOWN (Good Avoidance)
   - FP (False Positive): Predicted UP, Actual DOWN (Bad Trade - Loss)
   - FN (False Negative): Predicted DOWN, Actual UP (Missed Opportunity)
   - TP (True Positive): Predicted UP, Actual UP (Profitable Trade)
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
    print(f"Found {len(metadata)} filings to process.")
    
    # Initialize components
    try:
        extractor = SectionExtractor()
        nlp = FinBertEngine()
        tfidf_gen = TfidfFeatureGenerator(max_features=5000)
        market = MarketAnalyzer()
    except Exception as e:
        print(f"Error initializing components: {e}")
        return
        
    # Data Collectors
    corpus = []
    bert_embeddings = []
    targets = []
    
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
            label = 1 if car > 0 else 0
            
            # 3. Features
            emb = nlp.get_embeddings(mda_text)
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            targets.append(label)
            
            count += 1
            if count % 50 == 0:
                print(f"Processed {count} filings...")
            
        except Exception as e:
            continue
            
    if not targets:
        print("No valid data points.")
        return

    print("Generating TF-IDF...")
    X_tfidf = tfidf_gen.fit_transform(corpus).toarray()
    X_bert = np.array(bert_embeddings)
    X = np.hstack([X_bert, X_tfidf])
    y = np.array(targets)
    
    print(f"Dataset Shape: {X.shape}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # --- DEFINE MODELS ---
    models = {
        "Baseline: Logistic Regression": LogisticRegression(max_iter=1000),
        "Baseline: Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10),
        "Proposed: XGBoost (FinBERT+TFIDF)": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, 
            use_label_encoder=False, eval_metric='logloss', n_jobs=-1
        )
    }
    
    results = []
    report_buffer = []
    
    report_buffer.append(get_metric_definitions())
    report_buffer.append("\n================================================================================")
    report_buffer.append("                               MODEL COMPARISON RESULTS")
    report_buffer.append("================================================================================\n")
    
    print("\nTraining Models...")
    
    # MLflow Logging
    import mlflow
    import mlflow.sklearn
    import mlflow.xgboost
    
    mlflow.set_experiment("EventDriven_Financial_Signal")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            # Log Parameters
            mlflow.log_param("model_type", name)
            if "XGBoost" in name:
                mlflow.log_params(model.get_params())
            
            print(f"Training {name}...")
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
                "f1_score": f1
            })
            
            # Log Model Artifact
            if "XGBoost" in name:
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
            
            results.append({
                "Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1
            })
            
            # Add to Report
            report_buffer.append(f"Model: {name}")
            report_buffer.append("-" * 30)
            report_buffer.append(f"Accuracy : {acc:.2%}")
            report_buffer.append(f"Precision: {prec:.2%}")
            report_buffer.append(f"Recall   : {rec:.2%}")
            report_buffer.append(f"F1 Score : {f1:.2%}")
            report_buffer.append("\nConfusion Matrix:")
            report_buffer.append(str(cm))
            report_buffer.append("\n" + classification_report(y_test, preds))
            report_buffer.append("\n" + "="*50 + "\n")
            
            # Save XGBoost as the main model (Local Fallback)
            if "XGBoost" in name:
                joblib.dump(model, 'src/models/xgboost_model.pkl')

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