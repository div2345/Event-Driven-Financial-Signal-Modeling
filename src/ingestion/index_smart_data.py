import pandas as pd
from pathlib import Path
import re
import sys
from datetime import datetime

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import RAW_DIR

def parse_acceptance_datetime(header_text):
    # Pattern: <ACCEPTANCE-DATETIME>20260104120000
    match = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", header_text, re.IGNORECASE)
    if match:
        dt_str = match.group(1)
        # Parse YYYYMMDDHHMMSS -> YYYY-MM-DD
        return f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:8]}"
    return None

def index_smart_data():
    base_dir = RAW_DIR / "smart_ingestion" / "sec-edgar-filings"
    if not base_dir.exists():
        print(f"Directory not found: {base_dir}")
        return

    print(f"Indexing data in {base_dir}...")
    
    records = []
    
    # Structure: Ticker / 8-K / Accession / full-submission.txt
    # Walk the directory
    for ticker_dir in base_dir.iterdir():
        if not ticker_dir.is_dir(): continue
        
        ticker = ticker_dir.name
        form_dir = ticker_dir / "8-K"
        if not form_dir.exists(): continue
        
        for acc_dir in form_dir.iterdir():
            txt_file = acc_dir / "full-submission.txt"
            if txt_file.exists():
                try:
                    # Read first 100 lines for header
                    with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                        header = "".join([f.readline() for _ in range(100)])
                        
                    date_str = parse_acceptance_datetime(header)
                    
                    if date_str:
                        records.append({
                            'ticker': ticker,
                            'accession': acc_dir.name,
                            'date': date_str,
                            'filepath': str(txt_file),
                            'form': '8-K'
                        })
                    else:
                        # Fallback: try to guess from accession (not reliable for date, but ok)
                        # Actually, failing to get date is bad for Event Study.
                        print(f"Warning: No date found for {acc_dir.name}")
                        
                except Exception as e:
                    print(f"Error reading {acc_dir.name}: {e}")

    if records:
        df = pd.DataFrame(records)
        output_path = RAW_DIR / "metadata_smart.csv"
        df.to_csv(output_path, index=False)
        print(f"Indexed {len(df)} filings. Saved to {output_path}")
    else:
        print("No filings found.")

if __name__ == "__main__":
    index_smart_data()
