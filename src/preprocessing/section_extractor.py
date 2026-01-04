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
        for element in soup(["script", "style", "noscript"]):
            element.extract()
        
        # Get text with newline separators
        text = soup.get_text(separator='\n')
        
        # Collapse multiple spaces/tabs to single space, but preserve newlines
        # 1. Replace non-breaking spaces
        text = text.replace('\xa0', ' ')
        # 2. Collapse horizontal whitespace
        text = re.sub(r'[ \t]+', ' ', text)
        # 3. Collapse multiple newlines to max 2
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()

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
        return text

    def extract_item_types(self, text: str) -> list:
        """
        Extracts 8-K Item codes (e.g., 'Item 1.01', 'Item 2.02').
        Returns a list of unique items found.
        """
        # Regex for 'Item X.XX' case insensitive
        # Matches 'Item 1.01', 'Item 2.02', 'Item 5.02' etc.
        pattern = re.compile(r"Item\s+([0-9]\.[0-9]{2})", re.IGNORECASE)
        
        # Find all matches
        matches = pattern.findall(text)
        
        # We only care about the codes (e.g., '1.01')
        # Filter duplicates and sort
        unique_items = sorted(list(set(matches)))
        
        return unique_items

    def extract_event_text(self, text: str) -> str:
        """
        Extracts the narrative text for the most significant 8-K Item found.
        Prioritizes: 2.02 (Earnings), 8.01 (Other), 1.01 (Material Agreements).
        """
        # Priority list
        priorities = ['2.02', '8.01', '1.01', '7.01']
        
        # Normalize text for easier searching
        # Add newlines around Items to help regex
        text_norm = re.sub(r"(Item\s+[0-9]\.[0-9]{2})", r"\n\1\n", text, flags=re.IGNORECASE)
        
        found_section = None
        
        for item_code in priorities:
            # Regex to find specific item section
            # Look for "Item X.XX" ... capture text ... until next "Item" or "SIGNATURE"
            pattern = re.compile(
                r"Item\s+" + re.escape(item_code) + r".*?\n(.*?)(?=\nItem\s+[0-9]\.[0-9]{2}|\nSIGNATURE)",
                re.IGNORECASE | re.DOTALL
            )
            
            match = pattern.search(text_norm)
            if match:
                content = match.group(1).strip()
                if len(content) > 100: # Filter out empty TOC entries
                    found_section = content
                    # print(f"Found Item {item_code} content ({len(content)} chars)")
                    break
        
        if found_section:
            return found_section
            
        # Fallback 1: Try to find ANY Item section
        general_pattern = re.compile(r"Item\s+[0-9]\.[0-9]{2}.*?\n(.*?)(?=\nItem\s+[0-9]\.[0-9]{2}|\nSIGNATURE)", re.IGNORECASE | re.DOTALL)
        match = general_pattern.search(text_norm)
        if match:
            return match.group(1).strip()
            

    def extract_exhibit_from_submission(self, submission_text: str) -> str:
        """
        Parses a full SEC submission text file (SGML) to extract the content of Exhibit 99.1.
        If Exhibit 99.1 is not found, tries Exhibit 99.
        Returns the raw HTML/Text content of the exhibit, or None.
        """
        try:
            # Split by document tags to separate files
            documents = submission_text.split('<DOCUMENT>')
            
            for doc in documents:
                # Look for Exhibit 99.1 or 99
                # Regex for <TYPE>EX-99(.1)?
                if re.search(r"<TYPE>EX-99(\.1)?", doc, re.IGNORECASE):
                    # Extract content between <TEXT> tags
                    match = re.search(r'<TEXT>(.*?)</TEXT>', doc, re.DOTALL | re.IGNORECASE)
                    if match:
                        return match.group(1).strip()
            
            return None
        except Exception as e:
            logging.error(f"Error extracting exhibit: {e}")
            return None