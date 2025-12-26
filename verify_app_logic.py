import joblib
import pandas as pd
import numpy as np
import torch
from src.features.finbert_encoder import FinBertEngine
from pathlib import Path
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

def verify_logic():
    print("=== Manual App Logic Verification ===")
    
    # 1. Define Paths
    BASE_DIR = Path.cwd()
    MODEL_PATH = BASE_DIR / 'src' / 'models' / 'xgboost_model.pkl'
    VECT_PATH = BASE_DIR / 'src' / 'models' / 'tfidf_vectorizer.pkl'
    
    # 2. Load Artifacts
    if not MODEL_PATH.exists() or not VECT_PATH.exists():
        print("CRITICAL: Model or Vectorizer not found!")
        return

    print(f"Loading Model: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    
    print(f"Loading Vectorizer: {VECT_PATH}")
    vectorizer = joblib.load(VECT_PATH)
    
    print("Loading FinBERT Engine...")
    bert_engine = FinBertEngine()
    
    # 3. Test Input (Same as intended for Browser Test)
    test_text = "Apple Inc. reported record quarterly revenue of $119.6 billion, up 2 percent year over year, with all-time high earnings per share of $2.18. The company is very optimistic about future growth."
    print(f"\nTest Input: '{test_text[:50]}...'")
    
    # 4. Feature Generation
    print("Generating Features...")
    
    # A. FinBERT
    embedding = bert_engine.get_embeddings(test_text)
    print(f" - Embedding Shape: {embedding.shape}")
    print(f" - Embedding Norm: {np.linalg.norm(embedding):.2f}")
    
    # B. TF-IDF
    tfidf_vec = vectorizer.transform([test_text]).toarray()
    print(f" - TF-IDF Shape: {tfidf_vec.shape}")
    
    # C. Combine
    features = np.hstack((embedding.reshape(1, -1), tfidf_vec))
    print(f" - Combined Feature Shape: {features.shape}")
    
    # 5. Prediction
    print("Running Prediction...")
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    
    # 6. Interpret
    label = "POSITIVE" if prediction == 1 else "NEGATIVE"
    confidence = probability[1] if prediction == 1 else probability[0]
    
    print("\n=== RESULTS ===")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print("=================")

if __name__ == "__main__":
    verify_logic()
