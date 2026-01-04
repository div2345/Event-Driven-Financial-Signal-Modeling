import streamlit as st
import joblib
import pandas as pd
import numpy as np
from src.features.finbert_encoder import FinBertEngine

@st.cache_resource
def load_resources():
    try:
        model = joblib.load('src/models/xgboost_model.pkl')
        vectorizer = joblib.load('src/models/tfidf_vectorizer.pkl')
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None
    
    nlp = FinBertEngine()
    return model, vectorizer, nlp

def main():
    st.set_page_config(page_title="Event-Driven Signal Modeler", page_icon="💰")
    st.title("💰 Event-Driven Financial Signal Modeler")
    st.caption("Advanced NLP Pipeline: FinBERT Embeddings (1536-d Mean+Max) + TF-IDF (5000-d) -> XGBoost")
    
    model, vectorizer, nlp = load_resources()
    
    if not model:
        st.warning("Models not found. Please run 'python src/models/train_pipeline.py' first.")
        return
    
    ticker = st.text_input("Ticker Symbol (e.g., AAPL):", "AAPL")
    text = st.text_area("Enter MD&A Text or News:", height=300, 
                        placeholder="Paste text directly from a 10-K or news article here...")
    
    if st.button("Analyze Signal"):
        if not text:
            st.warning("Please enter some text.")
            return
            
        with st.spinner("Generating High-Dimensional Features..."):
            # 1. FinBERT Embedding
            emb = nlp.get_embeddings(text) # shape (1536,)
            
            # 2. TF-IDF
            tfidf = vectorizer.transform([text]).toarray()[0] # shape (5000,)
            
            # 3. Fuse
            features = np.hstack([emb, tfidf])
            
            # 4. Predict
            # XGBoost expects 2D array
            features_2d = features.reshape(1, -1)
            
            try:
                pred = model.predict(features_2d)[0]
                prob = model.predict_proba(features_2d)[0]
                
                confidence = prob[pred]
                
                st.write("---")
                st.header("Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if pred == 1:
                        st.success(f"**POSITIVE** Market Reaction")
                    else:
                        st.error(f"**NEGATIVE** Market Reaction")
                        
                with col2:
                    st.metric("Model Confidence", f"{confidence:.1%}")
                
                with st.expander("Feature Diagnostics"):
                    st.write(f"Embedding Norm: {np.linalg.norm(emb):.2f}")
                    st.write(f"Top TF-IDF Keywords: (Not interpretable in dense format)")
                    st.json({
                        "Embedding Dim": len(emb),
                        "TF-IDF Dim": len(tfidf),
                        "Total Features": len(features)
                    })
                    
            except Exception as e:
                st.error(f"Prediction Error: {e}")

if __name__ == "__main__":
    main()