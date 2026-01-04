import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.finbert_encoder import FinBertEngine
from src.features.tfidf_encoder import TfidfFeatureGenerator
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def load_data():
    print("Loading Data for Ablation Study...")
    meta_path = RAW_DIR / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError("Metadata not found.")
        
    metadata = pd.read_csv(meta_path)
    
    extractor = SectionExtractor()
    nlp = FinBertEngine()
    tfidf_gen = TfidfFeatureGenerator(max_features=5000)
    market = MarketAnalyzer()
    
    corpus = []
    bert_embeddings = []
    targets = []
    
    # Process Data
    for idx, row in metadata.iterrows():
        try:
            filepath = Path(row['filepath'])
            if not filepath.exists(): continue
            
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text: continue
            
            # Target
            car = market.get_car(row['ticker'], row['date'])
            if car is None: continue
            label = 1 if car > 0 else 0
            
            # Features
            emb = nlp.get_embeddings(mda_text)
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            targets.append(label)
            
        except Exception:
            continue
            
    if not targets:
        raise ValueError("No data found.")
        
    print("Generating TF-IDF...")
    X_tfidf = tfidf_gen.fit_transform(corpus).toarray()
    X_bert = np.array(bert_embeddings)
    y = np.array(targets)
    
    return X_bert, X_tfidf, y

def train_and_eval(X, y, name):
    print(f"\n--- Training Scenario: {name} ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
        use_label_encoder=False, 
        eval_metric='logloss',
        n_jobs=-1,
        device='cuda',
        tree_method='hist'
    )
    
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    
    print(f"Accuracy: {acc:.2%}")
    print(f"F1 Score: {f1:.2%}")
    return acc, f1

def run_ablation():
    try:
        X_bert, X_tfidf, y = load_data()
        
        results = []
        
        # Scenario 1: TF-IDF Only
        acc, f1 = train_and_eval(X_tfidf, y, "TF-IDF Only")
        results.append({"Scenario": "TF-IDF Only", "Accuracy": acc, "F1": f1})
        
        # Scenario 2: FinBERT Only
        acc, f1 = train_and_eval(X_bert, y, "FinBERT Only")
        results.append({"Scenario": "FinBERT Only", "Accuracy": acc, "F1": f1})
        
        # Scenario 3: Combined
        X_combined = np.hstack([X_bert, X_tfidf])
        acc, f1 = train_and_eval(X_combined, y, "Combined (Proposed)")
        results.append({"Scenario": "Combined", "Accuracy": acc, "F1": f1})
        
        # Summary
        df = pd.DataFrame(results)
        print("\n=== ABLATION STUDY RESULTS ===")
        print(df)
        
        out_path = Path("data/processed/ablation_results.txt")
        df.to_csv(out_path, index=False)
        print(f"Results saved to {out_path}")
        
    except Exception as e:
        print(f"Ablation Study Failed: {e}")

if __name__ == "__main__":
    run_ablation()
