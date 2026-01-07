import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.finbert_encoder import FinBertEngine
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

def run_debug():
    print("DEBUG: Initializing Backtesting Engine...")
    
    # Load Data (Re-running extraction to map back to Dates/Tickers)
    meta_path = RAW_DIR / "metadata.csv"
    metadata = pd.read_csv(meta_path)
    
    extractor = SectionExtractor()
    nlp = FinBertEngine()
    market = MarketAnalyzer() # Uses Cache
    
    corpus = []
    bert_embeddings = []
    item_types_list = []
    valid_indices = []
    
    print("DEBUG: Processing first 50 items...")
    
    count = 0
    for idx, row in metadata.iterrows():
        if count >= 50: break
        try:
            filepath = Path(row['filepath'])
            if not filepath.exists(): continue
            
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text: continue
            
            # Features
            emb = nlp.get_embeddings(mda_text)
            items = extractor.extract_item_types(extractor.clean_html(raw_html))
            if not items: items = ['UNKNOWN']
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            item_types_list.append(items)
            valid_indices.append(idx)
            
            count += 1
        except Exception:
            continue

    print("DEBUG: Generating Features...")
    X_bert = np.array(bert_embeddings)
    mlb = MultiLabelBinarizer()
    X_items = mlb.fit_transform(item_types_list)
    X = np.hstack([X_bert, X_items])
    
    df_valid = metadata.loc[valid_indices].reset_index(drop=True)
    
    # Simulate Predictions (Random for debug or just all 1)
    # We want to test Market Data retrieval, so let's force Signal=1
    df_valid['signal'] = 1
    df_valid['confidence'] = 0.99
    
    print("DEBUG: Simulating trades...")
    results = []
    for idx, row in df_valid.iterrows():
        ticker = row['ticker']
        date = row['date']
        
        try:
            hist = market._fetch_full_history(ticker)
            if hist is None or hist.empty: 
                print(f"No history for {ticker}")
                continue
            
            # --- FIX ATTEMPT ---
            # Smart TZ cleaning
            if not isinstance(hist.index, pd.DatetimeIndex):
                hist.index = pd.to_datetime(hist.index, utc=True)
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
            # -------------------
            
            event_dt = pd.to_datetime(date)
            # Ensure event_dt is naive
            if event_dt.tz is not None:
                event_dt = event_dt.tz_localize(None)
                
            start_loc = hist.index.searchsorted(event_dt)
            
            if start_loc + 6 >= len(hist): 
                print(f"Date out of bounds for {ticker} {date}")
                continue
                
            buy_row = hist.iloc[start_loc + 1]
            sell_row = hist.iloc[start_loc + 5]
            
            # Retrieve Close (Lazy fix for column access)
            def get_val(r):
                # Handle MultiIndex like (Price, Ticker) or just Price
                # Safe access
                try:
                    if 'Close' in r.index: return r['Close']
                    if 'Adj Close' in r.index: return r['Adj Close']
                    if len(r) == 1: return r.iloc[0]
                    # If multi-index, r might be Series but index is multi?
                    # No, iloc returns Series with column names as index
                    return r.iloc[0] # Blind guess
                except:
                    return 0
                
            buy_price = get_val(buy_row)
            sell_price = get_val(sell_row)
            
            ret = (sell_price - buy_price) / buy_price
            results.append(ret)
            print(f"Trade exec: {ticker} {ret:.2%}")
            
        except Exception as e:
            print(f"Error for {ticker}: {e}")
            
    print(f"DEBUG: Total Trades: {len(results)}")

if __name__ == "__main__":
    run_debug()
