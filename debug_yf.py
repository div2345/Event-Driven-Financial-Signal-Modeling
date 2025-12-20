import yfinance as yf
import pandas as pd

def debug_yfinance():
    ticker = "AAPL"
    start = "2025-04-20"
    end = "2025-05-30"
    
    print(f"Downloading {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, progress=False)
    
    print("Shape:", df.shape)
    print("Columns:", df.columns)
    print("Head:\n", df.head())
    
    try:
        adj = df['Adj Close']
        print("\nAccessed 'Adj Close' successfully.")
        print(adj.head())
    except Exception as e:
        print(f"\nFailed to access 'Adj Close': {e}")
        
    # Check what happens if we access it as a tuple if multiindex
    if isinstance(df.columns, pd.MultiIndex):
        print("\nMultiIndex Columns detected.")
        try:
            adj = df[('Adj Close', ticker)]
            print(f"Accessed ('Adj Close', '{ticker}') successfully.")
        except:
            print("Failed MultiIndex access.")

if __name__ == "__main__":
    debug_yfinance()
