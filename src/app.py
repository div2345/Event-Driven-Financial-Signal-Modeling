import streamlit as st
import joblib
import pandas as pd
import numpy as np
import sys
import requests
from bs4 import BeautifulSoup
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.features.finbert_encoder import FinBertEngine
from src.preprocessing.section_extractor import SectionExtractor

@st.cache_resource
def load_resources():
    try:
        # Load Model
        model = joblib.load('src/models/xgboost_model.pkl')
        
        # AGGRESSIVE FIX: Force Booster to CPU
        # set_params isn't enough for saved objects. We must touch the booster.
        try:
            model.get_booster().set_param({"device": "cpu"})
            model.get_booster().set_param({"tree_method": "hist"}) # generic hist (cpu)
        except Exception as e:
            st.warning(f"Could not force CPU mode: {e}")
            
        # Load Artifacts (for Item Classes)
        # We need this to shape the input vector correctly
        artifacts = joblib.load('src/models/dataset_artifacts.pkl')
        mlb_classes = artifacts['mlb_classes']
        
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None, None
    
    nlp = FinBertEngine()
    extractor = SectionExtractor()
    return model, mlb_classes, nlp, extractor

def extract_text_from_url(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script/style
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
            
        text = soup.get_text(separator=' ')
        # Clean whitespace
        text = ' '.join(text.split())
        return text
    except Exception as e:
        st.error(f"Error fetching URL: {e}")
        return None

def main():
    st.set_page_config(page_title="Event-Driven Financial Signal Modeler", page_icon="📈", layout="wide")
    st.title("📈 Event-Driven Financial Signal Modeler")
    st.caption("Architecture: FinBERT (Text) + Market Context -> Volatility Prediction")
    
    model, mlb_classes, nlp, extractor = load_resources()
    
    if not model:
        st.warning("Resources not found. Please run training pipeline first.")
        return
    
    # Input Method Selection
    input_method = st.radio("Input Method:", ["Text Input", "File Upload", "News/Filing URL"], horizontal=True)
    
    text_to_analyze = ""
    
    if input_method == "Text Input":
        text_to_analyze = st.text_area("Enter MD&A Text or News:", height=300, 
                            placeholder="Paste the content of any filing or news article here...")
                            
    elif input_method == "File Upload":
        uploaded_file = st.file_uploader("Upload a text file (txt, md, log)", type=['txt', 'md', 'csv', 'log'])
        if uploaded_file is not None:
            try:
                text_to_analyze = uploaded_file.read().decode("utf-8")
                st.info(f"Loaded {len(text_to_analyze)} characters from file.")
                with st.expander("View File Content"):
                    st.text(text_to_analyze[:2000] + "...")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                
    elif input_method == "News/Filing URL":
        url = st.text_input("Enter Public News URL:")
        if url:
            with st.spinner("Fetching content..."):
                extracted = extract_text_from_url(url)
                if extracted:
                    text_to_analyze = extracted
                    st.success(f"Extracted {len(text_to_analyze)} characters.")
                    with st.expander("View Extracted Text"):
                        st.text(text_to_analyze[:2000] + "...")

    if st.button("Analyze Signal", type="primary"):
        if not text_to_analyze:
            st.warning("Please provide input text.")
            return
            
        with st.spinner("Processing Signal..."):
            # 1. Text Features (768d)
            emb = nlp.get_embeddings(text_to_analyze) 
            
            # 2. Auto-Detect Context (Hidden)
            # We try to find "Item X.XX" in the text. 
            detected_items = extractor.extract_item_types(text_to_analyze)
            
            # Default to '8.01' (Other Events) or 'UNKNOWN' if nothing found
            # This is a safe fallback for general news which acts like "One-off events"
            if not detected_items:
                if '8.01' in mlb_classes:
                    selected_item = '8.01' 
                elif 'UNKNOWN' in mlb_classes:
                    selected_item = 'UNKNOWN'
                else:
                    selected_item = mlb_classes[0] # Fallback to first
            else:
                # Use the first valid one we find
                valid_items = [i for i in detected_items if i in mlb_classes]
                if valid_items:
                    selected_item = valid_items[0]
                else:
                    selected_item = 'UNKNOWN' if 'UNKNOWN' in mlb_classes else mlb_classes[0]
            
            # Construct Vector
            context_vec = np.zeros(len(mlb_classes))
            try:
                idx = np.where(mlb_classes == selected_item)[0][0]
                context_vec[idx] = 1
            except IndexError:
                pass # Should not happen with logic above
            
            # 3. Fuse
            features = np.hstack([emb, context_vec])
            features_2d = features.reshape(1, -1)
            
            # 4. Predict
            try:
                # Class 1 = High Volatility (>3% Move)
                prob = model.predict_proba(features_2d)[0][1]
                
                st.divider()
                st.subheader("Analysis Results")
                
                c1, c2, c3 = st.columns(3)
                
                with c1:
                    st.metric("Volatility Probability", f"{prob:.1%}")
                
                with c2:
                    if prob > 0.5:
                        st.error("**HIGH VOLATILITY SIGNAL**")
                        st.write("Predicted Move: >3%")
                    else:
                        st.success("**LOW VOLATILITY**")
                        st.write("Predicted Move: <3%")
                        
                with c3:
                    st.progress(float(prob), text="Risk Meter")
                
                # Insight
                with st.expander("Technical Details"):
                    st.write(f"**Detected Context**: {selected_item}")
                    st.write(f"**Input Length**: {len(text_to_analyze)} chars")
                    st.write(f"**Embedding Norm**: {np.linalg.norm(emb):.4f}")
                    
            except Exception as e:
                st.error(f"Prediction Error: {e}")

if __name__ == "__main__":
    main()