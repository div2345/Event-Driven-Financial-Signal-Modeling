import torch
import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path
from tqdm import tqdm
from transformers import BertTokenizer, BertForSequenceClassification
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.advanced_event_study import AdvancedMarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_finbert_score(text, model, tokenizer, device):
    """Run text through FinBERT and return probability of POSITIVE class."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        # Assuming Index 1 is Positive (need to verify mapping usually [Neutral, Pos, Neg] or [Neg, Pos])
        # FinBERT-pretrain (yiyanghkust) usually is just Pretrained, but we Fine-Tuned it on Binary [0, 1].
        # So Index 1 is Positive.
        return probs[0][1].item()


def load_fusion_dataset():
    # Check Cache First
    cache_path = PROCESSED_DIR / "fusion_dataset.csv"
    if cache_path.exists():
        logger.info("Loading Fusion Dataset from Cache...")
        df = pd.read_csv(cache_path)
        return df.drop('label', axis=1), df['label'].values
        
    logger.info("Building Fusion Dataset (Fresh)...")
    
    # 1. Load Paths
    meta_path = RAW_DIR / "metadata_smart.csv"
    model_path = PROCESSED_DIR / "finbert_finetuned"
    
    if not meta_path.exists(): raise FileNotFoundError("Metadata not found")
    if not model_path.exists(): raise FileNotFoundError("Fine-tuned model not found")
    
    metadata = pd.read_csv(meta_path)
    
    # 2. Load Resources
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Inference Device: {device}")
    
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()
    
    extractor = SectionExtractor()
    analyzer = AdvancedMarketAnalyzer()
    
    features = []
    
    # 3. Iterate and Fuse
    success_count = 0
    
    for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
        try:
            # A. Get Label & Quant Features First (Cheap)
            adv_feats = analyzer.get_advanced_features(row['ticker'], row['date'])
            if not adv_feats: continue
            
            # Label Logic (Existing)
            car = adv_feats['car_2d']
            if abs(car) < 0.02: continue # Threshold
            label = 1 if car > 0 else 0
            
            # B. Get Text Signal (Expensive)
            path = Path(row['filepath'])
            if not path.exists(): continue
            
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_sgml = f.read()
                
            # Extract
            signal_text = extractor.extract_exhibit_from_submission(raw_sgml)
            if not signal_text:
                clean_text = extractor.extract_event_text(extractor.clean_html(raw_sgml))
            else:
                clean_text = extractor.clean_html(signal_text)
                
            if len(clean_text) < 50: continue
            
            # Inference
            sentiment_prob = get_finbert_score(clean_text, model, tokenizer, device)
            
            # C. Combine
            features.append({
                'sentiment_prob': sentiment_prob,
                'volume_shock': adv_feats['volume_shock'],
                'volatility': adv_feats['volatility_30d'],
                'label': label
            })
            
            success_count += 1
            
        except Exception as e:
            continue
            
    logger.info(f"Fusion Dataset Created: {len(features)} samples.")
    
    # Save Feature Cache
    df = pd.DataFrame(features)
    df.to_csv(cache_path, index=False)
    logger.info(f"Saved cache to {cache_path}")
    
    return df.drop('label', axis=1), df['label'].values

def train_fusion_model():
    # 1. Build Data
    X, y = load_fusion_dataset()
    
    if len(X) < 50:
        logger.error("Not enough data for fusion.")
        return
        
    # Feature Engineering: Interaction
    X['interaction'] = X['sentiment_prob'] * X['volume_shock']
    
    # Stats
    print("\nDataset Stats:")
    print(X.describe())
        
    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Train XGBoost
    logger.info("Training Fusion (XGBoost)...")
    clf = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    clf.fit(X_train, y_train)
    
    # 4. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n=== FUSION MODEL RESULTS ===")
    print(f"Accuracy: {acc:.4f}")
    print("\nFeature Importance:")
    for name, imp in zip(X.columns, clf.feature_importances_):
        print(f"  {name}: {imp:.4f}")
    print("============================")
    
    # Try Save (Safe)
    try:
        clf.save_model(str(PROCESSED_DIR / "fusion_xgboost.json")) # Cast to str
    except Exception as e:
        logger.warning(f"Could not save model: {e}")

if __name__ == "__main__":
    train_fusion_model()
