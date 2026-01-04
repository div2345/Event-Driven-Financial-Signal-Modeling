from pathlib import Path
import re

def extract_exhibit_content():
    # Target a file KNOWN to have EX-99.1 based on previous scan
    target_path = Path("d:/BITS/Latest_Git/Event-Driven-Financial-Signal-Modeling/data/raw/smart_ingestion/sec-edgar-filings/AAPL/8-K/0000320193-25-000071/full-submission.txt")
    
    if not target_path.exists():
        print(f"File not found: {target_path}")
        return

    print(f"Extracting EX-99.1 from {target_path.name}...")
    
    try:
        with open(target_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
        # Regex to find the Document block for EX-99.1
        # Look for <TYPE>EX-99.1, then capture everything between <TEXT> and </TEXT>
        # Note: distinct documents are separated by <DOCUMENT> tags.
        
        # Strategy: distinct splits by <DOCUMENT>
        documents = content.split('<DOCUMENT>')
        
        for doc in documents:
            if "<TYPE>EX-99.1" in doc:
                print("Found match in document block!")
                
                # Extract text between <TEXT> and </TEXT>
                text_match = re.search(r'<TEXT>(.*?)</TEXT>', doc, re.DOTALL)
                if text_match:
                    raw_text = text_match.group(1)
                    print(f"\n--- Extracted Content (First 500 chars) ---\n")
                    print(raw_text[:500])
                    print(f"\n--- End of Preview ({len(raw_text)} chars total) ---")
                    return
                else:
                    print("Found TYPE tag but no TEXT tag?")
                    
        print("EX-99.1 not found in split blocks.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    extract_exhibit_content()
