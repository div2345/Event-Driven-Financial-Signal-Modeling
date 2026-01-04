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

TIC_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSION_URL = "https://data.sec.gov/submissions/CIK{:010d}.json"

def get_cik_map():
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(TIC_URL, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # Data is {0: {'cik_str': 123, 'ticker': 'AAA', 'title': '...'}, ...}
        mapping = {}
        for entry in data.values():
            mapping[entry['ticker']] = entry['cik_str']
        return mapping
    except Exception as e:
        print(f"Error fetching CIK map: {e}")
        return {}

def get_filings(cik, ticker, start_date="2015-01-01", form_types=['10-K', '8-K']):
    headers = {"User-Agent": USER_AGENT}
    url = SUBMISSION_URL.format(cik)
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            print(f"Failed to get submissions for {ticker}: {resp.status_code}")
            return []
        
        data = resp.json()
        filings = data.get('filings', {}).get('recent', {})
        
        results = []
        if not filings:
            return []
            
        for i in range(len(filings['accessionNumber'])):
            date_str = filings['filingDate'][i]
            if date_str < start_date:
                continue
                
            form = filings['form'][i]
            if form in form_types:
                results.append({
                    'ticker': ticker,
                    'cik': cik,
                    'accession': filings['accessionNumber'][i],
                    'date': date_str,
                    'doc_name': filings['primaryDocument'][i],
                    'form': form
                })
        return results
    except Exception as e:
        print(f"Error fetching filings for {ticker}: {e}")
        return []

def main():
    print("Initializing Ingestion (10-Year History: 2015-Present)...")
    print(f"User Agent: {USER_AGENT}")
    
    print("Fetching Ticker-CIK mapping...")
    cik_map = get_cik_map()
    if not cik_map:
        print("Could not fetch CIK mapping. Exiting.")
        return

    client = EdgarClient()
    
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
    
    print(f"Starting ingestion for {len(targets)} companies (2005-2025)...")
    
    all_metadata = []
    total_count = 0
    
    for tic in targets:
        if tic not in cik_map:
            print(f"Ticker {tic} not found in SEC map.")
            continue
            
        cik = cik_map[tic]
        print(f"Fetching metadata for {tic} (CIK: {cik})...")
        filings = get_filings(cik, tic, start_date="2005-01-01") 
        print(f"Found {len(filings)} filings since 2015.")
        
        for f in filings:
            # Check if file already exists to avoid re-downloading
            filename = f"{f['ticker']}_{f['accession']}.html"
            save_path = RAW_DIR / "sec_filings" / filename
            
            if save_path.exists():
                # print(f"Skipping {filename} (Exists)") # Reduce noise
                f['filepath'] = str(save_path)
                all_metadata.append(f)
                total_count += 1
                continue
                
            print(f"Downloading {f['ticker']} {f['form']} {f['date']}...")
            path = client.download_filing(f['ticker'], str(f['cik']), f['accession'], f['doc_name'])
            if path:
                f['filepath'] = path
                all_metadata.append(f)
                total_count += 1
            else:
                print("Skipped/Failed.")
            
            time.sleep(0.1) # Slight delay
        
        time.sleep(0.2)

    print(f"Ingestion Complete. Total filings in dataset: {total_count}")
    
    # Save metadata
    if total_count > 0:
        meta_pth = RAW_DIR / "metadata.csv"
        meta_df = pd.DataFrame(all_metadata)
        meta_df.to_csv(meta_pth, index=False)
        print(f"Metadata saved to {meta_pth}")

if __name__ == '__main__':
    main()
