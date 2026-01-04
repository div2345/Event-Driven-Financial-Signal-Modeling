from sec_edgar_downloader import Downloader
from datetime import datetime
import pandas as pd
from pathlib import Path
import sys
import shutil

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import RAW_DIR

def smart_ingest():
    # Setup Storage
    save_dir = RAW_DIR / "smart_ingestion"
    if save_dir.exists():
        # Clean up previous runs for debugging clarity
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize Downloader
    # Note: Using a placeholder email as required by SEC API
    dl = Downloader("MyCompany", "admin@mycompany.com", str(save_dir))
    
    targets = ['AAPL'] # Pilot run
    
    print(f"Starting Smart Ingestion for {len(targets)} companies...")
    print(f"Saving to: {save_dir}")
    
    for ticker in targets:
        print(f"\nProcessing {ticker}...")
        try:
            # Download 8-K filings from 2023-2024 to verify recent data
            # Limit to 5 to save time/bandwidth
            count = dl.get("8-K", ticker, limit=5, after="2023-01-01")
            print(f"Downloaded {count} filings for {ticker}")
            
        except Exception as e:
            print(f"Error for {ticker}: {e}")

if __name__ == "__main__":
    smart_ingest()
