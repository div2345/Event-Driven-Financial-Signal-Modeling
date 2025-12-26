import pandas as pd
import numpy as np
from src.features.event_study import MarketAnalyzer
import logging

# Configure logging to see info
logging.basicConfig(level=logging.INFO)

def verify_car():
    print("=== Analyzing CAR Calculation (Market Model) ===")
    
    analyzer = MarketAnalyzer()
    
    # Test Case: AAPL on a known historical date
    ticker = "AAPL"
    event_date = "2023-01-03" # Random date in history
    
    print(f"Ticker: {ticker}")
    print(f"Event Date: {event_date}")
    
    try:
        car = analyzer.get_car(ticker, event_date, window=2)
        print(f"\nCalculated CAR: {car}")
        
        if car is not None and isinstance(car, float):
            print("SUCCESS: CAR calculation returned a valid float.")
        else:
            print("FAILURE: CAR calculation returned None or invalid type.")
            
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")

if __name__ == "__main__":
    verify_car()
