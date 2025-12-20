import os
import time
import requests
import logging
from pathlib import Path
from config.settings import RAW_DIR, USER_AGENT

# Configure Logging
logging.basicConfig(
    filename='logs/ingestion.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class EdgarClient:
    def __init__(self):
        self.base_url = "https://www.sec.gov/Archives"
        self.headers = {"User-Agent": USER_AGENT}
        self.download_dir = RAW_DIR / "sec_filings"
        self.download_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_with_retry(self, url: str, retries: int = 3):
        for attempt in range(retries):
            try:
                response = requests.get(url, headers=self.headers, timeout=20)
                if response.status_code == 200:
                    time.sleep(0.15) # Rate limit compliance
                    return response
                elif response.status_code == 429:
                    logging.warning(f"Rate limited. Sleeping... ({attempt+1})")
                    time.sleep(10)
            except Exception as e:
                logging.error(f"Network error: {e}")
                time.sleep(2)
        return None

    def download_filing(self, ticker: str, cik: str, accession: str, doc_name: str):
        acc_clean = accession.replace('-', '')
        url = f"{self.base_url}/edgar/data/{cik}/{acc_clean}/{doc_name}"
        save_path = self.download_dir / f"{ticker}_{accession}.html"
        
        if save_path.exists():
            return str(save_path)

        logging.info(f"Downloading {ticker}...")
        resp = self._get_with_retry(url)
        if resp:
            with open(save_path, 'wb') as f:
                f.write(resp.content)
            return str(save_path)
        return None