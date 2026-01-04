import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification

class FinBertEngine:
    def __init__(self):
        self.model_name = "yiyanghkust/finbert-tone"
        print("Loading FinBERT...")
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = BertForSequenceClassification.from_pretrained(self.model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def get_embeddings(self, text: str):
        if not text: return np.zeros(1536)
        
        # Chunking strategy: Sliding Window
        # Max BERT tokens = 512. Special tokens [CLS] + [SEP] use 2.
        # Usable text tokens = 510.
        # Overlap requested = 128.
        # Stride = 510 - 128 = 382.
        
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_size = 510
        overlap = 128
        stride = chunk_size - overlap
        
        # Create sliding windows
        chunks = []
        for i in range(0, len(tokens), stride):
            chunk = tokens[i:i + chunk_size]
            chunks.append(chunk)
            # Stop if we've reached the end
            if i + chunk_size >= len(tokens):
                break
        
        # Limit chunks to avoid OOM (increased limit slightly for better coverage)
        chunks = chunks[:510] # Arbitrary high limit
        
        embeddings_list = []
        
        # Batch Processing Optimization
        batch_size = 32 
        
        # Process chunks in batches
        with torch.no_grad():
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i:i + batch_size]
                
                # Convert list of lists (ints) to padded tensor
                # We need to manually prepare input_ids and attention_mask
                # 'pad' expects a dict like {'input_ids': [[...], [...]]}
                padded = self.tokenizer.pad(
                    {'input_ids': batch_chunks},
                    padding=True,
                    return_tensors="pt"
                )
                
                input_ids = padded['input_ids'].to(self.device)
                attention_mask = padded['attention_mask'].to(self.device)
                
                # Model Inference
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                
                # Extract [CLS] embeddings for the whole batch
                # shape: (batch_size, hidden_dim) e.g. (32, 768)
                cls_embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
                
                if len(embeddings_list) == 0:
                    embeddings_list = cls_embeddings
                else:
                    embeddings_list = np.vstack([embeddings_list, cls_embeddings])
        
        if len(embeddings_list) == 0: return np.zeros(1536)

        # Mean Pooling (Average Sentiment)
        mean_embedding = np.mean(embeddings_list, axis=0)
        
        # Max Pooling (Strongest Signal)
        max_embedding = np.max(embeddings_list, axis=0)
        
        # Concatenate: [Mean, Max] -> 768 * 2 = 1536 dimensions
        final_embedding = np.concatenate([mean_embedding, max_embedding])
        return final_embedding