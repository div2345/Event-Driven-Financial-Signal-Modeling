from sec_edgar_downloader import Downloader
from datetime import datetime
import pandas as pd
from pathlib import Path
import sys
import shutil

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import RAW_DIR

def run_smart_ingestion():
    # Setup Storage
    save_dir = RAW_DIR / "smart_ingestion"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Downloader
    # Note: Using a placeholder email as required by SEC API
    dl = Downloader("MyCompany", "admin@mycompany.com", str(save_dir))
    
    # Expanded High-Performance Target List (Top 50 S&P 500, Sector Diversified)
    targets = [
        # Tech
        'AAPL', 'MSFT', 'GOOG', 'AMZN', 'META', 'NVDA', 'TSLA', 'AMD', 'INTC', 'IBM',
        'ORCL', 'CSCO', 'CRM', 'ADBE', 'QCOM',
        # Finance
        'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'BLK', 'V', 'MA', 'AXP',
        # Consumer
        'PG', 'KO', 'PEP', 'WMT', 'COST', 'DIS', 'NKE', 'MCD', 'SBUX', 'HD',
        # Healthcare
        'JNJ', 'PFE', 'MRK', 'ABBV', 'LLY', 'UNH', 'CVS', 'AMGN', 'GILD', 'BIIB',
        # Energy/Industrial
        'XOM', 'CVX', 'GE', 'BA', 'CAT', 'UPS', 'F', 'GM', 'HON', 'MMM'
    ] 
    
    # Configuration
    START_DATE = "2020-01-01" # 5 Year Window
    LIMIT_PER_TICKER = 40    # ~8 filings per year (includes items 1,2,5,8)
    
    print(f"Starting Smart Ingestion for {len(targets)} companies ({START_DATE} to Present)...")
    print(f"Saving to: {save_dir}")
    
    success_count = 0
    
    for i, ticker in enumerate(targets):
        print(f"\n[{i+1}/{len(targets)}] Processing {ticker}...")
        try:
            # Download 8-Ks
            count = dl.get("8-K", ticker, after=START_DATE, download_details=False) 
            # Note: download_details=False implies full-submission.txt (which we want for parsing)
            
            print(f"  Downloaded {count} filings")
            success_count += 1
            
        except Exception as e:
            print(f"  Error for {ticker}: {e}")

    print(f"\nIngestion Complete. Processed {success_count} companies.")

if __name__ == "__main__":
    run_smart_ingestion()
