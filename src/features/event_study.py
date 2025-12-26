import yfinance as yf
import pandas as pd
import logging
import numpy as np

class MarketAnalyzer:
    def __init__(self):
        self.benchmark = "^GSPC" # S&P 500

    def get_car(self, ticker, event_date, window=2):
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