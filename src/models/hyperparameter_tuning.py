import optuna
import pandas as pd
import numpy as np
import joblib
import logging
import sys
import json
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.finbert_encoder import FinBertEngine
from src.features.tfidf_encoder import TfidfFeatureGenerator
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def load_data():
    """
    Loads and preprocesses data for tuning.
    This effectively duplicates the loading logic from train_pipeline to ensure independence.
    """
    print("Loading data for Hyperparameter Tuning...")
    meta_path = RAW_DIR / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError("Metadata not found.")
        
    metadata = pd.read_csv(meta_path)
    
    # Initialize components
    extractor = SectionExtractor()
    nlp = FinBertEngine()
    tfidf_gen = TfidfFeatureGenerator(max_features=5000)
    market = MarketAnalyzer()
    
    corpus = []
    bert_embeddings = []
    targets = []
    
    # Limit for tuning speed if needed, or use full dataset
    # For now using full valid dataset
    count = 0
    for idx, row in metadata.iterrows():
        try:
            param_ticker = row['ticker']
            param_date = row['date']
            filepath = Path(row['filepath'])
            
            if not filepath.exists(): continue
                
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text: continue
                
            car = market.get_car(param_ticker, param_date)
            if car is None: continue
            label = 1 if car > 0 else 0
            
            emb = nlp.get_embeddings(mda_text)
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            targets.append(label)
            
            count += 1
            if count % 50 == 0:
                print(f"Loaded {count} filings...")
                
        except Exception as e:
            continue
            
    if not targets:
        raise ValueError("No valid data points found.")
        
    print("Generating TF-IDF...")
    X_tfidf = tfidf_gen.fit_transform(corpus).toarray()
    X_bert = np.array(bert_embeddings)
    X = np.hstack([X_bert, X_tfidf])
    y = np.array(targets)
    
    return X, y

def objective(trial, X, y):
    # Define Hyperparameters
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'n_jobs': -1,
        'random_state': 42
    }
    
    # Dynamic CV splits for small datasets
    min_class_size = min(np.bincount(y))
    n_splits = 5
    if min_class_size < 5:
        n_splits = max(2, min_class_size)
    
    if n_splits < 2:
        # Fallback for extremely small/imbalanced data: ShuffleSplit
        from sklearn.model_selection import ShuffleSplit
        cv = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
    scores = []
    
    for train_idx, val_idx in cv.split(X, y):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        model = XGBClassifier(**param)
        model.fit(X_train_fold, y_train_fold)
        preds = model.predict(X_val_fold)
        scores.append(accuracy_score(y_val_fold, preds))
        
    return np.mean(scores)

def run_optimization(n_trials=50):
    try:
        X, y = load_data()
        print(f"Data Loaded. Shape: {X.shape}")
        
        study = optuna.create_study(direction="maximize")
        study.optimize(lambda trial: objective(trial, X, y), n_trials=n_trials)
        
        print("\nBest trial:")
        trial = study.best_trial
        print(f"  Value: {trial.value}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")
            
        # Save Best Params
        best_params_path = Path("src/models/best_params.json")
        with open(best_params_path, "w") as f:
            json.dump(trial.params, f, indent=4)
        print(f"Best parameters saved to {best_params_path}")
        
        # Save Study Statistics
        fig = optuna.visualization.plot_optimization_history(study)
        # fig.write_image("docs/optuna_history.png") # Requires plotly-orca or kaleido
        
    except Exception as e:
        print(f"Optimization failed: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    args = parser.parse_args()
    
    run_optimization(n_trials=args.trials)
