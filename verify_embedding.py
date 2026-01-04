from src.features.finbert_encoder import FinBertEngine
import numpy as np

def test_emb():
    print("Initializing Engine...")
    nlp = FinBertEngine()
    
    text = "This is a test sentence for financial sentiment analysis." * 50 # Make it longer
    
    print("Generating Embedding...")
    emb = nlp.get_embeddings(text)
    
    print("Shape:", emb.shape)
    print("Vector subset:", emb[:5])
    
    if emb.shape == (1536,):
        print("SUCCESS: Embedding shape is correct (1536-d Mean+Max).")
    else:
        print(f"FAILURE: Shape is {emb.shape}")

if __name__ == "__main__":
    test_emb()
