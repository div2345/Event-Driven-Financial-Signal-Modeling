from pathlib import Path
import sys
import warnings
import pandas as pd
from bs4 import XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from config.settings import RAW_DIR

def test_extraction():
    print("Testing Event Text Extraction...")
    extractor = SectionExtractor()
    
    # Load metadata to find some files
    meta_path = RAW_DIR / "metadata.csv"
    if not meta_path.exists():
        print("No metadata found.")
        return
        
    df = pd.read_csv(meta_path)
    # Pick a few random samples (e.g. 8-K)
    samples = df[df['form'] == '8-K'].head(5)
    
    for idx, row in samples.iterrows():
        path = Path(row['filepath'])
        if not path.exists(): continue
        
        print(f"\nScanning: {row['ticker']} ({path.name})")
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read()
            
        clean = extractor.clean_html(raw)
        
        # 1. Test Items
        items = extractor.extract_item_types(clean)
        print(f"  Items Found: {items}")
        
        # 2. Test Content
        event_text = extractor.extract_event_text(clean)
        print(f"  Event Text Length: {len(event_text)}")
        print(f"  Snippet: {event_text[:200]}...")
        print("-" * 50)

if __name__ == "__main__":
    test_extraction()
