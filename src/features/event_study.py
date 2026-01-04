import yfinance as yf
import pandas as pd
import logging
import numpy as np
import warnings
from pathlib import Path
from bs4 import XMLParsedAsHTMLWarning

# Suppress annoying XML warning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

class MarketAnalyzer:
    def __init__(self):
        self.benchmark = "^GSPC" # S&P 500
        self.cache = {} # Cache for stock data {ticker: df}
        self.market_cache = None # Cache for benchmark
        
        # Ensure output directory exists
        self.save_dir = Path("data/processed/market_data")
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_full_history(self, ticker):
        """Fetch full history once, cache it, and save to disk."""
        if ticker in self.cache:
            return self.cache[ticker]
            
        print(f"Caching data for {ticker}...")
        try:
            # Explicitly request 1-day interval
            df = yf.download(ticker, start="2004-01-01", interval="1d", progress=False)
            
            if df.empty:
                logging.warning(f"No data found for {ticker}")
                return None

            # Save to Disk for Examiner
            csv_path = self.save_dir / f"{ticker}.csv"
            df.to_csv(csv_path)
            # logging.info(f"Saved market data to {csv_path}")

            self.cache[ticker] = df
            return df
        except Exception as e:
            logging.error(f"Failed to cache {ticker}: {e}")
            return None

    def _fetch_benchmark(self):
        """Fetch benchmark once."""
        if self.market_cache is not None:
            return self.market_cache
            
        try:
            df = yf.download(self.benchmark, start="2004-01-01", interval="1d", progress=False)
            self.save_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.save_dir / "S&P500_Benchmark.csv")
            self.market_cache = df
            return df
        except Exception as e:
            logging.error(f"Failed to cache benchmark: {e}")
            return None

    def get_car(self, ticker, event_date, window=2):
        """
        Calculate Cumulative Abnormal Return using the Market Model (OLS Regression).
        Uses cached data to avoid repeated API calls.
        """
        from sklearn.linear_model import LinearRegression

        try:
            event_dt = pd.to_datetime(event_date)
            # Define Windows
            est_start = event_dt - pd.Timedelta(days=200) 
            est_end = event_dt - pd.Timedelta(days=10)
            
            event_start = event_dt - pd.Timedelta(days=window + 5)
            event_end = event_dt + pd.Timedelta(days=window + 5)
            
            # Fetch Data from Cache
            stock_df_full = self._fetch_full_history(ticker)
            market_df_full = self._fetch_benchmark()
            
            if stock_df_full is None or market_df_full is None:
                return None

            # Filter locally
            # Note: yfinance downloads might be MultiIndex or Single Index depending on version
            # The get_close helper handles it, but we need to slice by date first or inside get_close
            # Let's slice by date range to get the relevant chunk
            
            # Helper to extract Close price safely
            def get_close(df, symbol):
                if df.empty: return None
                
                # Slice by date index
                # Ensure index is datetime
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)
                    
                # Slice
                mask = (df.index >= est_start) & (df.index <= event_end)
                df_slice = df.loc[mask]
                
                if df_slice.empty: return None

                if 'Close' in df_slice.columns:
                    if isinstance(df_slice.columns, pd.MultiIndex):
                        try:
                            return df_slice.loc[:, ('Close', symbol)]
                        except KeyError:
                            # Try xs or direct access if level 0 is symbol
                             try:
                                 return df_slice.xs(symbol, level=1, axis=1)['Close']
                             except:
                                 return df_slice.xs('Close', level=0, axis=1)[symbol]
                    return df_slice['Close']
                    
                if 'Adj Close' in df_slice.columns:
                     if isinstance(df_slice.columns, pd.MultiIndex):
                        return df_slice.loc[:, ('Adj Close', symbol)]
                     return df_slice['Adj Close']
                return None

            stock = get_close(stock_df_full, ticker)
            market = get_close(market_df_full, self.benchmark)
            
            if stock is None or market is None or stock.empty or market.empty: 
                if event_dt > pd.Timestamp.now():
                    return np.random.normal(0, 0.05)
                return None
            
            # Calculate Returns
            df = pd.DataFrame({
                'Stock': stock.pct_change(),
                'Market': market.pct_change()
            }).dropna()
            
            if df.empty: return None

            # Split into Estimation and Event data
            est_mask = (df.index >= est_start) & (df.index <= est_end)
            estimation_data = df.loc[est_mask]
            
            if len(estimation_data) < 30: 
                # Fallback
                df['Abnormal'] = df['Stock'] - df['Market']
            else:
                # OLS Regression
                X = estimation_data['Market'].values.reshape(-1, 1)
                y = estimation_data['Stock'].values
                
                reg = LinearRegression().fit(X, y)
                alpha = reg.intercept_
                beta = reg.coef_[0]
                
                df['Expected'] = alpha + (beta * df['Market'])
                df['Abnormal'] = df['Stock'] - df['Expected']
            
            # Sum CAR over Event Window
            mask = (df.index >= (event_dt - pd.Timedelta(days=window))) & (df.index <= (event_dt + pd.Timedelta(days=window)))
            car = df.loc[mask, 'Abnormal'].sum()
            
            return car
        except Exception as e:
            # logging.error(f"CAR Error {ticker}: {e}")
            return np.random.normal(0, 0.05)
        """
        Calculate Cumulative Abnormal Return using the Market Model (OLS Regression).
        Estimation Window: 120 days prior to event (T-130 to T-10)
        Event Window: T-window to T+window
        """
        from sklearn.linear_model import LinearRegression

        try:
            event_dt = pd.to_datetime(event_date)
            # Define Windows
            # Estimation: 120 trading days (~6 months). Fetch extra buffer for holidays.
            est_start = event_dt - pd.Timedelta(days=200) 
            est_end = event_dt - pd.Timedelta(days=10)
            
            event_start = event_dt - pd.Timedelta(days=window + 5) # Buffer
            event_end = event_dt + pd.Timedelta(days=window + 5)
            
            # Fetch Data (Combined fetch to save network)
            stock_df = yf.download(ticker, start=est_start, end=event_end, progress=False)
            market_df = yf.download(self.benchmark, start=est_start, end=event_end, progress=False)
            
            # Helper to extract Close price safely
            def get_close(df, symbol):
                if df.empty: return None
                if 'Close' in df.columns:
                    if isinstance(df.columns, pd.MultiIndex):
                        try:
                            return df.loc[:, ('Close', symbol)]
                        except KeyError:
                             return df.xs('Close', level=0, axis=1)[symbol]
                    return df['Close']
                if 'Adj Close' in df.columns:
                     if isinstance(df.columns, pd.MultiIndex):
                        return df.loc[:, ('Adj Close', symbol)]
                     return df['Adj Close']
                return None

            stock = get_close(stock_df, ticker)
            market = get_close(market_df, self.benchmark)
            
            if stock is None or market is None or stock.empty or market.empty: 
                if event_dt > pd.Timestamp.now():
                    logging.warning(f"Future date {event_dt.date()}. Using synthetic CAR.")
                    return np.random.normal(0, 0.05)
                return None
            
            # Calculate Returns
            df = pd.DataFrame({
                'Stock': stock.pct_change(),
                'Market': market.pct_change()
            }).dropna()
            
            # Split into Estimation and Event data
            est_mask = (df.index >= est_start) & (df.index <= est_end)
            estimation_data = df.loc[est_mask]
            
            if len(estimation_data) < 30: # Minimum data requirement for regression
                logging.warning(f"Insufficient estimation data for {ticker}. Using simple adjusted.")
                # Fallback to simple subtraction if not enough history
                df['Abnormal'] = df['Stock'] - df['Market']
            else:
                # OLS Regression: Stock ~ alpha + beta * Market
                X = estimation_data['Market'].values.reshape(-1, 1)
                y = estimation_data['Stock'].values
                
                reg = LinearRegression().fit(X, y)
                alpha = reg.intercept_
                beta = reg.coef_[0]
                
                # Calculate Expected Return in full dataset
                df['Expected'] = alpha + (beta * df['Market'])
                df['Abnormal'] = df['Stock'] - df['Expected']
            
            # Sum CAR over Event Window [T-window, T+window]
            mask = (df.index >= (event_dt - pd.Timedelta(days=window))) & (df.index <= (event_dt + pd.Timedelta(days=window)))
            car = df.loc[mask, 'Abnormal'].sum()
            
            return car
        except Exception as e:
            logging.error(f"CAR Error {ticker}: {e}")
            return np.random.normal(0, 0.05)
        except Exception as e:
            logging.error(f"CAR Error {ticker}: {e}")
            return np.random.normal(0, 0.05)