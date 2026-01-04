from src.features.event_study import MarketAnalyzer
import pandas as pd

def debug_car():
    print("Initializing MarketAnalyzer...")
    market = MarketAnalyzer()
    
    ticker = "AAPL"
    date = "2020-01-02" # Known trading day
    
    print(f"\n--- Debugging get_car for {ticker} on {date} ---")
    
    # Manually step through get_car logic
    df_full = market._fetch_full_history(ticker)
    if df_full is None:
        print("ERROR: df_full is None")
        return
        
    print(f"Full DF Shape: {df_full.shape}")
    print(f"Full DF Columns: {df_full.columns}")
    
    event_dt = pd.to_datetime(date)
    est_start = event_dt - pd.Timedelta(days=200)
    event_end = event_dt + pd.Timedelta(days=7)
    
    print(f"Slice Range: {est_start} to {event_end}")
    
    # Try Slicing
    mask = (df_full.index >= est_start) & (df_full.index <= event_end)
    df_slice = df_full.loc[mask]
    
    print(f"Slice Shape: {df_slice.shape}")
    
    if df_slice.empty:
        print("ERROR: Slice is empty! Check index types.")
        print(f"Index Type: {type(df_full.index)}")
        print(f"Sample Index: {df_full.index[0]}")
        return

    # Try Column Access
    symbol = ticker
    target_col = None
    
    if 'Close' in df_slice.columns:
        print("Found 'Close' in columns.")
        if isinstance(df_slice.columns, pd.MultiIndex):
            print("Columns are MultiIndex.")
            try:
                target_col = df_slice.loc[:, ('Close', symbol)]
                print("Accessed via loc[:, ('Close', symbol)]")
            except KeyError:
                print("Failed loc[:, ('Close', symbol)]")
                try:
                    target_col = df_slice.xs('Close', level=0, axis=1)[symbol]
                    print("Accessed via xs('Close')")
                except KeyError:
                     print("Failed xs")
        else:
             target_col = df_slice['Close']
    else:
        print("'Close' NOT in columns.")
        
    if target_col is None:
        print("ERROR: Could not extract Close price column.")
    else:
        print(f"SUCCESS: Extracted {len(target_col)} rows of prices.")

    # Run actual function
    car = market.get_car(ticker, date)
    print(f"\nFinal get_car Result: {car}")

if __name__ == "__main__":
    debug_car()
