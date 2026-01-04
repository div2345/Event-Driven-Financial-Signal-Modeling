import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)
import logging

# Add project root
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.section_extractor import SectionExtractor
from src.features.event_study import MarketAnalyzer
from config.settings import RAW_DIR, PROCESSED_DIR

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepFinancialDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def load_data(limit=None):
    logger.info("Loading Data for Deep Learning...")
    # Update to use the Smart Ingestion Index
    meta_path = RAW_DIR / "metadata_smart.csv"
    if not meta_path.exists():
        logger.error(f"Metadata file not found: {meta_path}")
        return [], []
        
    metadata = pd.read_csv(meta_path)
    
    extractor = SectionExtractor()
    market = MarketAnalyzer()
    
    texts = []
    labels = []
    
    count = 0
    exhibit_hits = 0
    
    for idx, row in metadata.iterrows():
        if limit and count >= limit: break
        
        try:
            # Load Data
            path = Path(row['filepath'])
            if not path.exists(): continue
            
            # --- FILTER 1: Only 8-Ks for now ---
            if row['form'] != '8-K': continue
            
            # Get Market Label
            car = market.get_car(row['ticker'], row['date'])
            if car is None: continue
            
            # --- FILTER 2: Thresholding (Signal Strength) ---
            if abs(car) < 0.02: continue # 2% Move Required
            
            label = 1 if car > 0 else 0
            
            # Get Text Signal
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_sgml = f.read()
            
            # 1. Try to extract Exhibit 99.1 (Press Release)
            signal_text = extractor.extract_exhibit_from_submission(raw_sgml)
            
            if signal_text:
                # Found the gold standard data
                clean_text = extractor.clean_html(signal_text)
                exhibit_hits += 1
            else:
                # Fallback: Parse the main SGML blob (messy but better than nothing)
                clean_text = extractor.clean_html(raw_sgml)
                # Try to find specific item
                clean_text = extractor.extract_event_text(clean_text)
            
            if len(clean_text) < 50: continue # Skip empty/junk
            
            texts.append(clean_text)
            labels.append(label)
            
            count += 1
            if count % 100 == 0:
                logger.info(f"Loaded {count} samples... (Exhibits Found: {exhibit_hits})")
                
        except Exception as e:
            logger.warning(f"Error processing {row['ticker']}: {e}")
            continue
            
    logger.info(f"Final Dataset Size: {len(texts)} (Exhibits Found: {exhibit_hits})")
    return texts, labels

def main():
    # 1. Config
    MODEL_NAME = "yiyanghkust/finbert-pretrain"
    BATCH_SIZE = 8 # Fit in 8GB VRAM
    EPOCHS = 3
    LR = 2e-5
    
    # 2. Load Data
    texts, labels = load_data()
    
    if len(texts) < 50:
        logger.error("Not enough data to train!")
        return

    # 3. Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    
    # 4. Tokenize
    logger.info(f"Tokenizing with {MODEL_NAME}...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize(batch_texts):
        return tokenizer(
            batch_texts, 
            truncation=True, 
            padding=True, 
            max_length=512
        )
        
    train_encodings = tokenize(train_texts)
    val_encodings = tokenize(val_texts)
    
    train_dataset = DeepFinancialDataset(train_encodings, train_labels)
    val_dataset = DeepFinancialDataset(val_encodings, val_labels)
    
    # 5. Model Setup
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Check GPU
    if torch.cuda.is_available():
        logger.info(f"Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        logger.warning("GPU not available! Training will be slow.")
        
    # 6. Trainer
    training_args = TrainingArguments(
        output_dir='./results_deep_learning',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE*2,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch",  # Updated for transformers > 4.41
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=True, # Mixed Precision for RTX 3070 Ti
        learning_rate=LR,
        report_to="none" # Disable wandb/mlflow for now to keep simple
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer) # Dynamic padding
    )
    
    # 7. Train
    logger.info("Starting Training...")
    trainer.train()
    
    # 8. Evaluate
    logger.info("Evaluating...")
    eval_results = trainer.evaluate()
    print("\n---------------------------------------------------")
    print(f"Final Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"Final F1 Score: {eval_results['eval_f1']:.4f}")
    print("---------------------------------------------------")
    
    # Save Model
    model_path = PROCESSED_DIR / "finbert_finetuned"
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    logger.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
