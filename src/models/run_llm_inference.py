import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
import logging

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.preprocessing.section_extractor import SectionExtractor
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_llm():
    """Download and Load Phi-3-mini-4k-instruct (Q4_K_M) GGUF."""
    # Pivot to Phi-3 for Speed (3.8B vs 8B) on CPU
    REPO_ID = "microsoft/Phi-3-mini-4k-instruct-gguf"
    FILENAME = "Phi-3-mini-4k-instruct-q4.gguf"
    
    logger.info(f"Downloading {FILENAME} from {REPO_ID}...")
    model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    logger.info(f"Model saved at: {model_path}")
    
    # Initialize Llama (works for Phi GGUF too)
    llm = Llama(
        model_path=model_path,
        n_gpu_layers=0, # CPU Mode
        n_ctx=4096,
        verbose=False
    )
    return llm

def analyze_earning(llm, text):
    """Ask LLM if the text indicates a Beat/Positive surprise."""
    
    # Truncate text to fit context (~2000 tokens for prompt safety)
    if len(text) > 8000: text = text[:8000]
    
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a senior financial analyst. Your job is to extract the "Earnings Surprise" from a press release.
Determine if the company BEAT analyst expectations, RAISED guidance, or reported POSITIVE results.

Return ONLY a single word: "POSITIVE" (for beat/raise), "NEGATIVE" (for miss/lower), or "NEUTRAL".
<|eot_id|><|start_header_id|>user<|end_header_id|>

Analyze this earnings press release:
{text}

Result:<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
    
    output = llm(
        prompt, 
        max_tokens=10, 
        stop=["<|eot_id|>", "\n"], 
        echo=False
    )
    
    ans = output['choices'][0]['text'].strip().upper()
    
    if "POSITIVE" in ans: return 1
    if "NEGATIVE" in ans: return -1
    return 0

def main():
    # 1. Load Data
    meta_path = RAW_DIR / "metadata_smart.csv"
    if not meta_path.exists(): return
    
    metadata = pd.read_csv(meta_path)
    extractor = SectionExtractor()
    market = MarketAnalyzer() # New: Load Market Data
    
    # 2. Setup LLM
    try:
        llm = setup_llm()
    except Exception as e: return

    results = []
    correct = 0
    total = 0
    
    # 3. Inference Loop
    # Limit to 20 samples into ~5 mins
    logger.info("Starting Validation Loop (n=20)...")
    
    print(f"Total Rows: {len(metadata)}")
    
    for idx, row in metadata.iterrows():
        # Filter for 8-K
        if '8-K' not in str(row['form']): continue

        # A. Get Label (Ground Truth)
        car = market.get_car(row['ticker'], row['date'])
        
        if car is None: continue
        if abs(car) < 0.02: continue 
        
        true_label = 1 if car > 0 else -1
            
        # B. Get Text
        path = Path(row['filepath'])
        if not path.exists():
            print(f"DEBUG: FAIL_PATH {row['ticker']} {path}")
            continue
            
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            raw = f.read()  
            
        text = extractor.extract_exhibit_from_submission(raw)
        if not text: text = extractor.extract_event_text(extractor.clean_html(raw))
        else: text = extractor.clean_html(text)
        
        if len(text) < 100:
            print(f"DEBUG: FAIL_TEXT {row['ticker']} Len={len(text)}")
            continue
            
        # C. Run Inference
        print(f"\nAnalyzing {row['ticker']} ({row['date']})...")
        pred_label = analyze_earning(llm, text)
        
        # D. Score
        if pred_label == 0:
            print(f" -> LLM Neutral. Market: {car:.1%}. (Skipped)")
            continue 
            
        is_correct = (pred_label == true_label)
        if is_correct: correct += 1
        total += 1
        
        print(f" -> Prediction: {pred_label} | Market: {true_label} ({car:.1%}) | Correct: {is_correct}")
        print(f" -> Running Accuracy: {correct}/{total} ({correct/total:.1%})")
        
        results.append({'ticker': row['ticker'], 'pred': pred_label, 'true': true_label, 'car': car})
        
        if total >= 20: break
            
    # 4. Save
    df = pd.DataFrame(results)
    df.to_csv(PROCESSED_DIR / "llm_accuracy_test.csv", index=False)

if __name__ == "__main__":
    main()
