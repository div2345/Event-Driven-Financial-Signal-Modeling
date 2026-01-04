import requests
import json
import time
import os
import sys
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.ingestion.edgar_scraper import EdgarClient
from config.settings import USER_AGENT, RAW_DIR

def main():
    print("Initializing SMOKE Ingestion (AAPL only, 2024)...")
    
    # Just AAPL
    targets = ['AAPL']
    cik_map = {'AAPL': 320193}
    
    client = EdgarClient()
    all_metadata = []
    
    # Manual minimal metadata fetch
    headers = {"User-Agent": USER_AGENT}
    url = "https://data.sec.gov/submissions/CIK0000320193.json"
    
    resp = requests.get(url, headers=headers)
    data = resp.json()
    filings = data['filings']['recent']
    
    count = 0
    for i in range(len(filings['accessionNumber'])):
        date_str = filings['filingDate'][i]
        if date_str < "2024-01-01":
            continue
        
        form = filings['form'][i]
        if form not in ['10-K', '8-K', '10-Q']:
            continue
            
        ticker = 'AAPL'
        cik = 320193
        acc = filings['accessionNumber'][i]
        doc = filings['primaryDocument'][i]
        
        print(f"Downloading {ticker} {form} {date_str}...")
        path = client.download_filing(ticker, str(cik), acc, doc)
        
        if path:
            all_metadata.append({
                'ticker': ticker,
                'cik': cik,
                'accession': acc,
                'date': date_str,
                'doc_name': doc,
                'form': form,
                'filepath': path
            })
            count += 1
            if count >= 5: # Limit to 5 filings for speed
                break
                
    meta_pth = RAW_DIR / "metadata.csv"
    pd.DataFrame(all_metadata).to_csv(meta_pth, index=False)
    print(f"Smoke Ingestion Complete. {count} filings saved to {meta_pth}")

if __name__ == '__main__':
    main()
