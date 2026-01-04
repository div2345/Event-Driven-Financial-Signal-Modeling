import pandas as pd
from pathlib import Path
from src.preprocessing.section_extractor import SectionExtractor
from src.features.event_study import MarketAnalyzer

def debug_loop():
    print("Loading Metadata...")
    meta_path = Path("data/raw/metadata.csv")
    if not meta_path.exists():
        print("Metadata not found.")
        return
        
    metadata = pd.read_csv(meta_path)
    print(f"Loaded {len(metadata)} rows.")
    
    extractor = SectionExtractor()
    market = MarketAnalyzer()
    
    from src.features.finbert_encoder import FinBertEngine
    try:
        nlp = FinBertEngine()
        print("FinBERT Model Loaded.")
    except Exception as e:
        print(f"Failed to load FinBERT: {e}")
        return
    
    print("\n--- Testing Top 10 Rows ---")
    for idx, row in metadata.head(10).iterrows():
        print(f"\nRow {idx}: {row['ticker']} | {row['date']}")
        
        filepath = Path(row['filepath'])
        if not filepath.exists():
            print("  [SKIP] Filepath does not exist.")
            continue
            
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                raw_html = f.read()
            print(f"  File Read: {len(raw_html)} chars")
            
            mda_text = extractor.extract_mda(extractor.clean_html(raw_html))
            if not mda_text:
                print("  [SKIP] MDA Text empty.")
                continue
            print(f"  MDA Text extracted: {len(mda_text)} chars")
            
            param_ticker = row['ticker']
            param_date = row['date']
            
            car = market.get_car(param_ticker, param_date)
            if car is None:
                print("  [SKIP] CAR is None.")
                continue
                
            print(f"  [SUCCESS] CAR: {car:.4f}")
            
            emb = nlp.get_embeddings(mda_text)
            print(f"  [SUCCESS] Embedding Shape: {emb.shape}")
            
        except Exception as e:
            print(f"  [ERROR] {e}")

if __name__ == "__main__":
    debug_loop()
