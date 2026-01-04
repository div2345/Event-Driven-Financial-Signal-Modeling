from .event_study import MarketAnalyzer
import pandas as pd
import numpy as np
import logging

class AdvancedMarketAnalyzer(MarketAnalyzer):
    def get_advanced_features(self, ticker, event_date):
        """
        Returns a dictionary of features:
        - car_2d: Cumulative Abnormal Return (Existing)
        - volume_shock: Event Vol / Avg Vol (Pre-Event)
        - volatility_30d: Annualized Volatility (30 days prior)
        """
        try:
            event_dt = pd.to_datetime(event_date)
            
            # Fetch Data using parent cache
            stock_df = self._fetch_full_history(ticker)
            if stock_df is None or stock_df.empty: return None
            
            # Ensure index is datetime
            if not isinstance(stock_df.index, pd.DatetimeIndex):
                stock_df.index = pd.to_datetime(stock_df.index)

            # 1. Volume Shock
            # Baseline: T-20 to T-2
            base_start = event_dt - pd.Timedelta(days=30) # approx 20 trading days
            base_end = event_dt - pd.Timedelta(days=2)
            
            # Event: T and T+1
            evt_start = event_dt
            evt_end = event_dt + pd.Timedelta(days=1)
            
            # Slice safely
            mask_base = (stock_df.index >= base_start) & (stock_df.index <= base_end)
            mask_evt = (stock_df.index >= evt_start) & (stock_df.index <= evt_end)
            
            df_base = stock_df.loc[mask_base]
            df_evt = stock_df.loc[mask_evt]
            
            vol_shock = 1.0
            if not df_base.empty and not df_evt.empty:
                # Handle MultiIndex for yfinance
                vol_col = 'Volume'
                if isinstance(stock_df.columns, pd.MultiIndex):
                    try:
                        base_vol = df_base.xs(vol_col, level=0, axis=1)[ticker]
                        evt_vol = df_evt.xs(vol_col, level=0, axis=1)[ticker]
                    except:
                        # Fallback try loc
                         base_vol = df_base.loc[:, (vol_col, ticker)]
                         evt_vol = df_evt.loc[:, (vol_col, ticker)]
                else:
                    base_vol = df_base['Volume']
                    evt_vol = df_evt['Volume']
                
                avg_vol = base_vol.mean()
                curr_vol = evt_vol.mean()
                
                if avg_vol > 0:
                    vol_shock = curr_vol / avg_vol
            
            # 2. Volatility (30d)
            # Window: T-40 to T-5 (approx 30 trading days)
            vol_start = event_dt - pd.Timedelta(days=45)
            vol_end = event_dt - pd.Timedelta(days=5)
            
            mask_vol = (stock_df.index >= vol_start) & (stock_df.index <= vol_end)
            df_vol = stock_df.loc[mask_vol]
            
            volatility = 0.2 # Default
            if len(df_vol) > 10:
                # Get close prices
                if isinstance(stock_df.columns, pd.MultiIndex):
                     closes = df_vol.xs('Close', level=0, axis=1)[ticker]
                else:
                     closes = df_vol['Close']
                     
                returns = closes.pct_change().dropna()
                volatility = returns.std() * np.sqrt(252) # Annualized
            
            # 3. Get CAR (Reuse existing)
            car = self.get_car(ticker, event_date)
            if car is None: car = 0.0
            
            return {
                'volume_shock': float(vol_shock),
                'volatility_30d': float(volatility),
                'car_2d': float(car)
            }
            
        except Exception as e:
            logging.error(f"Adv Feature Error {ticker}: {e}")
            return None
