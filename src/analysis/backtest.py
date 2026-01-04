import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.finbert_encoder import FinBertEngine
from src.features.tfidf_encoder import TfidfFeatureGenerator
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

def calculate_max_drawdown(cumulative_returns):
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    return drawdown.min()

def calculate_sharpe_ratio(returns, risk_free_rate=0.03):
    excess_returns = returns - risk_free_rate/252
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

def run_backtest():
    print("Initializing Backtesting Engine...")
    
    # Load Model
    model_path = "src/models/xgboost_model.pkl"
    if not Path(model_path).exists():
        print("Model not found. Run training first.")
        return
    model = joblib.load(model_path)
    print("Model loaded.")

    # Load Vectorizer (Must use same vocab as training)
    vec_path = "src/models/tfidf_vectorizer.pkl"
    if not Path(vec_path).exists():
        print("TF-IDF Vectorizer not found.")
        return
    tfidf_vec = joblib.load(vec_path)
    print("TF-IDF Vectorizer loaded.")

    # Load Data (Re-running extraction to map back to Dates/Tickers)
    meta_path = RAW_DIR / "metadata.csv"
    metadata = pd.read_csv(meta_path)
    
    extractor = SectionExtractor()
    nlp = FinBertEngine()
    market = MarketAnalyzer() # Uses Cache
    
    corpus = []
    bert_embeddings = []
    valid_indices = []
    
    print("Re-processing data for alignment (Fast Mode with Cache)...")
    
    count = 0
    for idx, row in metadata.iterrows():
        try:
            filepath = Path(row['filepath'])
            if not filepath.exists(): continue
            
            # 1. Read & Extract
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text: continue
            
            # 2. Check Validity (Must match training pipeline logic exactly)
            # Train pipeline skips if CAR is None
            if market.get_car(row['ticker'], row['date']) is None:
                continue
            
            # 3. Features
            emb = nlp.get_embeddings(mda_text)
            
            corpus.append(mda_text)
            bert_embeddings.append(emb)
            valid_indices.append(idx)
            
            count += 1
            if count % 500 == 0:
                print(f"Verified & Processed {count} items...")
            
        except Exception:
            continue

    if not valid_indices:
        print("No data found.")
        return

    # Create Feature Matrix
    print("Generating Features...")
    # TF-IDF: Transform only (do not fit)
    X_tfidf = tfidf_vec.transform(corpus).toarray()
    X_bert = np.array(bert_embeddings)
    X = np.hstack([X_bert, X_tfidf])
    
    # Filter metadata to valid rows
    df_valid = metadata.loc[valid_indices].reset_index(drop=True)
    
    # Split to get the Test Set (Random State 42 matches train_pipeline)
    _, X_test, _, df_test = train_test_split(X, df_valid, test_size=0.2, random_state=42)
    
    print(f"Backtesting on {len(df_test)} events (Test Set)...")
    
    # Generate Predictions
    probs = model.predict_proba(X_test)[:, 1] # Probability of Class 1 (UP)
    preds = (probs > 0.5).astype(int)
    
    df_test = df_test.copy()
    df_test['signal'] = preds
    df_test['confidence'] = probs
    
    # Simulation
    results = []
    
    print("Simulating trades using Cached Market Data...")
    for idx, row in df_test.iterrows():
        ticker = row['ticker']
        date = row['date']
        signal = row['signal']
        
        if signal == 0:
            continue # Cash / No trade
            
        # Get Returns from Cache
        try:
            # Fetch full history from cache
            hist = market._fetch_full_history(ticker)
            if hist is None or hist.empty: continue
            
            # Ensure DateTime Index
            if not isinstance(hist.index, pd.DatetimeIndex):
                hist.index = pd.to_datetime(hist.index)
            
            event_dt = pd.to_datetime(date)
            
            # Slice T+1 to T+5
            # Find insertion point to avoid missing dates issues
            start_loc = hist.index.searchsorted(event_dt)
            
            # Need T+1 (start_loc + 1)
            # Check bounds
            if start_loc + 6 >= len(hist): 
                continue
                
            # Buy at Open of T+1
            buy_row = hist.iloc[start_loc + 1]
            # Sell at Close of T+5
            sell_row = hist.iloc[start_loc + 5]
            
            # Handle MultiIndex if present (Price, Ticker)
            def get_val(row, col):
                # If MultiIndex columns like (Price, Ticker)
                if isinstance(hist.columns, pd.MultiIndex):
                    try:
                        return row[(col, ticker)]
                    except:
                        # Fallback for old yfinance or single level
                        return row[col]
                return row[col]

            buy_price = get_val(buy_row, 'Open')
            sell_price = get_val(sell_row, 'Close')
            
            if pd.isna(buy_price) or pd.isna(sell_price) or buy_price == 0:
                continue

            ret = (sell_price - buy_price) / buy_price
            
            results.append({
                'ticker': ticker,
                'date': date,
                'return': ret,
                'type': 'Long'
            })
            
        except Exception as e:
            # print(f"Error for {ticker}: {e}")
            continue
            
    # Analysis
    if not results:
        print("No trades executed.")
        return
        
    df_trades = pd.DataFrame(results)
    avg_return = df_trades['return'].mean()
    win_rate = (df_trades['return'] > 0).mean()
    
    print("\n" + "="*40)
    print("BACKTEST RESULTS (Test Set)")
    print("="*40)
    print(f"Total Trades  : {len(df_trades)}")
    print(f"Win Rate      : {win_rate:.2%}")
    print(f"Avg Return/Trade : {avg_return:.2%}")
    print(f"Best Trade    : {df_trades['return'].max():.2%}")
    print(f"Worst Trade   : {df_trades['return'].min():.2%}")
    
    # Histogram
    plt.figure(figsize=(10,6))
    df_trades['return'].hist(bins=30, alpha=0.7, color='green')
    plt.title("Distribution of Trade Returns (Model Predicted UP)")
    plt.xlabel("Return")
    plt.ylabel("Frequency")
    plt.axvline(0, color='black', linestyle='--')
    plt.savefig(PROCESSED_DIR / "backtest_returns_dist.png")
    print(f"Plot saved to {PROCESSED_DIR / 'backtest_returns_dist.png'}")

if __name__ == "__main__":
    run_backtest()
