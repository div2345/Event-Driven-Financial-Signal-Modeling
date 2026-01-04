from src.features.event_study import MarketAnalyzer
import pandas as pd

def show_sample():
    print("Initializing MarketAnalyzer...")
    market = MarketAnalyzer()
    
    ticker = "AAPL"
    print(f"\nFetching data for {ticker} (should trigger download and save)...")
    
    # helper method _fetch_full_history is internal but we can call it for demo
    df = market._fetch_full_history(ticker)
    
    if df is not None:
        print("\n--- SAMPLE DATA (First 5 Rows) ---")
        print(df.head())
        
        print("\n--- DATA INFO ---")
        print(df.info())
        
        saved_path = market.save_dir / f"{ticker}.csv"
        if saved_path.exists():
            print(f"\nSUCCESS: File saved to: {saved_path}")
            print(f"File Size: {saved_path.stat().st_size / 1024:.2f} KB")
        else:
            print("\nFAILURE: File not found on disk.")
    else:
        print("Failed to fetch data.")

if __name__ == "__main__":
    show_sample()
