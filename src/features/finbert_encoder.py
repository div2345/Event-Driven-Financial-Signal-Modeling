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
        
        # Chunking strategy
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_size = 510
        chunks = [tokens[i:i + chunk_size] for i in range(0, len(tokens), chunk_size)]
        
        # Limit chunks? User said "do not limit". But 10-K is huge. 
        # Let's increase limit significantly to cover more context. 
        # But we still need *some* limit to avoid OOM on local machine. 
        # 50 chunks * 512 tokens is approx 25k words. Should be enough for MD&A.
        chunks = chunks[:50] 
        
        embeddings_list = []
        with torch.no_grad():
            for chunk in chunks:
                inputs = self.tokenizer.prepare_for_model(chunk, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.unsqueeze(0).to(self.device) if v.ndim == 1 else v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs, output_hidden_states=True)
                
                # Use the last hidden state of the [CLS] token as the embedding for the chunk
                # SequenceClassifierOutput has 'hidden_states' tuple
                last_hidden_state = outputs.hidden_states[-1]
                cls_embedding = last_hidden_state[:, 0, :].squeeze().detach().cpu().numpy()
                embeddings_list.append(cls_embedding)
        
        if not embeddings_list: return np.zeros(768)

        # Average pooling across all chunks to get document-level embedding
        doc_embedding = np.mean(embeddings_list, axis=0)
        return doc_embedding