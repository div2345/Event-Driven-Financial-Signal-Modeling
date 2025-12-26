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
        if not text: return np.zeros(768)
        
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
        with torch.no_grad():
            for chunk in chunks:
                inputs = self.tokenizer.prepare_for_model(chunk, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.unsqueeze(0).to(self.device) if v.ndim == 1 else v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs, output_hidden_states=True)
                
                # Use the last hidden state of the [CLS] token as the embedding for the chunk
                last_hidden_state = outputs.hidden_states[-1]
                cls_embedding = last_hidden_state[:, 0, :].squeeze().detach().cpu().numpy()
                embeddings_list.append(cls_embedding)
        
        if not embeddings_list: return np.zeros(768)

        # Average pooling across all chunks to get document-level embedding
        doc_embedding = np.mean(embeddings_list, axis=0)
        return doc_embedding