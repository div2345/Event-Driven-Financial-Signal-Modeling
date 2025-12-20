# Implementation Plan - Event-Driven Financial Signal Modeling

## Goal Description
The goal is to align the project with the user's research objectives by upgrading the feature engineering pipeline. Instead of simple sentiment scores, we will extract rich semantic features using **FinBERT Embeddings** and statistical features using **TF-IDF**. These will be concatenated and fed into an XGBoost model to predict market reaction (CAR).

## User Review Required
> [!IMPORTANT]
> The dataset is now large (1000+ filings). Generating 768-dim embeddings for all of them will take time. I will implement batch processing / caching to manage this.
> TF-IDF will be limited to `max_features=1000` to keep the feature space manageable for the local machine.

## Proposed Changes

### Features Component
#### [MODIFY] [finbert_encoder.py](file:///d:/BITS/Semester04/CODE/Ver%202/EventDriven_Project/src/features/finbert_encoder.py)
- Change `get_sentiment_signal` to `get_embeddings`.
- Return the pooled output (768 dimensions) from the BERT model instead of softmax probabilities.

#### [NEW] [tfidf_encoder.py](file:///d:/BITS/Semester04/CODE/Ver%202/EventDriven_Project/src/features/tfidf_encoder.py)
- Implement `TfidfFeatureGenerator` class.
- Use `sklearn.feature_extraction.text.TfidfVectorizer`.
- Method to fit on corpus and transform documents.

### Models Component
#### [MODIFY] [train_pipeline.py](file:///d:/BITS/Semester04/CODE/Ver%202/EventDriven_Project/src/models/train_pipeline.py)
- **Feature Union**: Combine FinBERT embeddings + TF-IDF vectors.
- **Dimensionality**: Handle the larger feature set (X shape will be ~1768).
- **Target**: Ensure we are effectively predicting Market Direction (Binary) or Amplitude (Regression). I will stick to Binary Classification for "Direction" as per the current setup but with better features.

## Verification Plan
### Automated Tests
- Run `train_pipeline.py` and check the shape of `X_train`. It should be `(N_samples, 768 + N_tfidf)`.
- Verify model accuracy improves or stays robust.

### Manual Verification
- Check `model_evaluation.txt` for updated metrics.
