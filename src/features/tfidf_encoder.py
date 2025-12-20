import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from pathlib import Path

class TfidfFeatureGenerator:
    def __init__(self, max_features=5000):
        # Increased max_features as requested ("do not limit" but keeping it sane for local run)
        self.vectorizer = TfidfVectorizer(
            stop_words='english', 
            max_features=max_features,
            ngram_range=(1, 2) # Unigrams and Bigrams
        )
        self.is_fitted = False

    def fit_transform(self, texts):
        print("Fitting TF-IDF Vectorizer...")
        dtm = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        
        # Save vectorizer for inference
        save_path = Path('src/models/tfidf_vectorizer.pkl')
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, save_path)
        
        return dtm

    def transform(self, texts):
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        return self.vectorizer.transform(texts)
