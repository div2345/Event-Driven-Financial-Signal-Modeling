import re
from bs4 import BeautifulSoup
import logging

class SectionExtractor:
    def __init__(self):
        # Regex for Item 7 (MD&A)
        self.mda_start = re.compile(r"item\s+7\.?\s+management", re.IGNORECASE)
        self.mda_end = re.compile(r"item\s+7a\.?\s+quantitative", re.IGNORECASE)

    def clean_html(self, raw_html: str) -> str:
        soup = BeautifulSoup(raw_html, 'lxml')
        for element in soup(["script", "style", "table", "noscript"]):
            element.extract()
        return re.sub(r'\s+', ' ', soup.get_text(separator=' ')).strip()

    def extract_mda(self, text: str) -> str:
        starts = [m.start() for m in self.mda_start.finditer(text)]
        ends = [m.start() for m in self.mda_end.finditer(text)]
        
        candidates = []
        for s in starts:
            for e in ends:
                if e > s:
                    candidate = text[s:e]
                    if len(candidate) > 1000: # Filter out TOC links
                        candidates.append(candidate)
                        break 
        
        if candidates:
            return max(candidates, key=len)
            
        # Fallback for 8-K or if MD&A not found: Return text
        # Limit to reasonable length for FinBERT
        return text[:10000]