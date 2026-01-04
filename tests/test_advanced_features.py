import sys
from pathlib import Path
import logging

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.features.advanced_event_study import AdvancedMarketAnalyzer

def test_features():
    logging.basicConfig(level=logging.INFO)
    analyzer = AdvancedMarketAnalyzer()
    
    # Test on AAPL Earnings Date (approx)
    # AAPL Q1 2024 Earnings: Feb 1, 2024
    ticker = 'AAPL'
    date = '2024-02-01'
    
    print(f"Testing Advanced Features for {ticker} on {date}...")
    features = analyzer.get_advanced_features(ticker, date)
    
    if features:
        print("\nSuccess! Features:")
        for k, v in features.items():
            print(f"  {k}: {v:.4f}")
            
        assert 'volume_shock' in features
        assert 'volatility_30d' in features
        assert 'car_2d' in features
    else:
        print("Failed to get features.")

if __name__ == "__main__":
    test_features()
