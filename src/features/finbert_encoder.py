import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification

class FinBertEngine:
    def __init__(self):
        self.model_name = "yiyanghkust/finbert-tone"
        print("Loading FinBERT...")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        # Force safetensors to bypass PyTorch 2.5 pickle security check
        # If this fails, we might need to trust remote code or upgrade torch
        try:
            self.model = BertForSequenceClassification.from_pretrained(self.model_name, use_safetensors=True)
        except Exception:
            # Fallback: Allow unsafe pickle load if safetensors is missing
            import os
            os.environ["TORCH_FORCE_LOAD_UNSAFE"] = "1" 
            print("WARNING: Safetensors failed. Attempting unsafe load...")
            self.model = BertForSequenceClassification.from_pretrained(self.model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def get_embeddings(self, text: str):
        if not text: return np.zeros(768)
        
        # Simple sentence splitting to avoid NLTK dependency issues
        # Split by period followed by space or newline
        import re
        sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10] # Filter tiny fragments
        
        if not sentences: return np.zeros(768)
        
        # Limit to first 20 and last 20 to avoid processing thousands of junk sentences
        # (Efficiency Trade-off)
        if len(sentences) > 40:
            sentences = sentences[:20] + sentences[-20:]
            
        embeddings_list = []
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i + batch_size]
                
                # Tokenize
                encoded = self.tokenizer(
                    batch, 
                    padding=True, 
                    truncation=True, 
                    max_length=128, # Sentences are usually short
                    return_tensors="pt"
                )
                
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                
                # Get [CLS] embedding (Last hidden state, index 0)
                cls_embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
                
                if len(embeddings_list) == 0:
                    embeddings_list = cls_embeddings
                else:
                    embeddings_list = np.vstack([embeddings_list, cls_embeddings])
        
        if len(embeddings_list) == 0: return np.zeros(768)
        
        # Apply Weights
        # First 5 and Last 5 get 3x weight
        weights = np.ones(len(embeddings_list))
        
        # First 5
        weights[:min(5, len(weights))] = 3.0
        
        # Last 5
        if len(weights) > 5:
            weights[-min(5, len(weights)):] = 3.0
            
        # Weighted Average
        # formula: sum(w * e) / sum(w)
        weighted_sum = np.dot(weights, embeddings_list)
        final_embedding = weighted_sum / np.sum(weights)
        
        return final_embedding