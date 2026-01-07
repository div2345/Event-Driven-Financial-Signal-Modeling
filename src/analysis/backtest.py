import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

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
    print("Initializing Backtesting Engine (Instant Mode)...")
    
    # Load Dataset Artifacts (Computed by train_pipeline.py)
    artifacts_path = "src/models/dataset_artifacts.pkl"
    if not Path(artifacts_path).exists():
        print("Dataset artifacts not found. Wait for training to complete.")
        return
        
    print("Loading pre-computed dataset...")
    artifacts = joblib.load(artifacts_path)
    X = artifacts["X"]
    y = artifacts["y"]
    df_valid = artifacts["df_valid"]
    
    # Load Model
    model_path = "src/models/xgboost_model.pkl"
    if not Path(model_path).exists():
        print("Model not found.")
        return
    model = joblib.load(model_path)
    print("Model loaded.")
    
    # Split Test Set (Must match training split exactly using random_state)
    # Note: data was saved BEFORE split in train_pipeline.py
    print("Splitting Test Set (20%)...")
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    _, df_test = train_test_split(df_valid, test_size=0.2, random_state=42)
    df_test = df_test.reset_index(drop=True)
    
    print(f"Backtesting on {len(df_test)} events...")
    
    # Predictions
    probs = model.predict_proba(X_test)[:, 1]
    df_test['signal'] = (probs > 0.5).astype(int)
    df_test['confidence'] = probs
    
    # Initialize Market Analyzer (Cached)
    market = MarketAnalyzer()
    
    # Simulate
    results = []
    print("Simulating trades...")
    
    for idx, row in df_test.iterrows():
        ticker = row['ticker']
        date = row['date']
        signal = row['signal']
        
        if signal == 0: continue
            
        try:
            # Robust Fetch
            hist = market._fetch_full_history(ticker)
            if hist is None or hist.empty: continue
            
            # Robust TZ/Date
            if not isinstance(hist.index, pd.DatetimeIndex):
                hist.index = pd.to_datetime(hist.index, errors='coerce')
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
                
            event_dt = pd.to_datetime(date)
            if event_dt.tz is not None:
                event_dt = event_dt.tz_localize(None)
                
            start_loc = hist.index.searchsorted(event_dt)
            
            if start_loc + 6 >= len(hist): continue
            
            buy_price = hist.iloc[start_loc+1]['Close']
            sell_price = hist.iloc[start_loc+5]['Close']
            
            if isinstance(buy_price, pd.Series): buy_price = buy_price.iloc[0]
            if isinstance(sell_price, pd.Series): sell_price = sell_price.iloc[0]
            
            ret = (sell_price - buy_price) / buy_price
            
            results.append({
                'ticker': ticker,
                'date': date,
                'return': ret,
                'confidence': row['confidence']
            })
            
        except Exception as e:
            # print(f"Error {ticker}: {e}")
            continue
            
    if not results:
        print("No trades executed.")
        return
        
    # Analysis & Plotting
    df_trades = pd.DataFrame(results)
    avg_return = df_trades['return'].mean()
    win_rate = (df_trades['return'] > 0).mean()
    sharpe = calculate_sharpe_ratio(df_trades['return'])
    max_dd = calculate_max_drawdown((1 + df_trades['return']).cumprod())
    
    print("\n" + "="*40)
    print("BACKTEST RESULTS (Test Set)")
    print("="*40)
    print(f"Total Trades     : {len(df_trades)}")
    print(f"Win Rate         : {win_rate:.2%}")
    print(f"Average Return   : {avg_return:.2%}")
    print(f"Sharpe Ratio     : {sharpe:.2f}")
    print(f"Max Drawdown     : {max_dd:.2%}")
    print("="*40)
    
    # Save Plots
    df_trades['cumulative'] = (1 + df_trades['return']).cumprod()
    plt.figure(figsize=(10, 6))
    plt.plot(df_trades['cumulative'].values)
    plt.title('Strategy Equity Curve')
    plt.savefig(PROCESSED_DIR / "backtest_equity_curve.png")
    
    # Confidence
    df_trades['bucket'] = pd.qcut(df_trades['confidence'], q=5, labels=False)
    bucket_returns = df_trades.groupby('bucket')['return'].mean()
    plt.figure(figsize=(8, 5))
    bucket_returns.plot(kind='bar')
    plt.title('Return by Confidence Bucket')
    plt.savefig(PROCESSED_DIR / "backtest_confidence_buckets.png")
    print("Plots saved.")

if __name__ == "__main__":
    run_backtest()
