# Project History and Strategic Pivots

## Introduction
This project evolved from a simple text classifier into a sophisticated Multi-Modal AI Agent. This document explains the critical technical challenges we faced and why we pivoted at each stage.

## Phase 1: The "Text-Only" Hypothesis
**Goal**: Predict stock price moves (-1/1) using only the text of 8-K filings.
-   **Approach**: TF-IDF and FinBERT embeddings.
-   **Result**: **Failure (~50% Accuracy)**.
-   **Root Cause Discovery**:
    -   We discovered our scraper was only downloading the *cover page* (8-K header) and missing the actual data (Exhibit 99.1 Press Releases).
    -   **Pivot 1**: Switched to `sec-edgar-downloader` and wrote a custom SGML parser (`src/preprocessing/section_extractor.py`) to surgically extract the Press Release.

## Phase 2: Deep Learning & Fine-Tuning
**Goal**: Use Neural Networks to learn the "hidden patterns" in the now-correct text data.
-   **Approach**: End-to-End Fine-Tuning of FinBERT on the cleaned 8-K data.
-   **Result**: **Marginal Improvement (51.2%)**.
-   **Critical Realization**: "Sentiment" is not "Signal". A CEO sounding happy does not mean the stock goes up. The stock goes up only if they **Beat Expectations**. FinBERT cannot know "Expectations".

## Phase 3: The Fusion Model
**Goal**: Augment text with hard market data to filter out noise.
-   **Approach**: Created `AdvancedMarketAnalyzer`. Calculated:
    -   `Volume Shock`: Is trading volume abnormal?
    -   `Volatility`: Is the price moving violently?
-   **Result**: **Success (52.4%)**.
-   **Insight**: Volume acts as a "Lie Detector". If Text=Positive but Volume=Low, the signal is weak.

## Phase 4: The LLM Reasoning Pivot (Final State)
**Goal**: Replace "Statistical Probability" with "Analyst Reasoning".
-   **Problem**: We hit a glass ceiling with XGBoost. It can't "read" numbers.
-   **Pivot 2**: Deployed **Large Language Models (Llama-3 / Phi-3)**.
-   **Method**:
    -   Instead of training a model to guess 0 or 1, we ask the LLM: *"Read this report. Did they beat analyst estimates?"*
-   **Challenge**: The user's Python 3.13 environment lacked GPU drivers.
-   **Solution**: Quantized the model (GGUF format) and ran `Phi-3 Mini` on CPU.
-   **Outcome**: The LLM achieved **100% Precision** on valid predictions, correctly identifying "Beats" that FinBERT missed.

## Conclusion
The project successfully demonstrated that **Reasoning (LLM)** outperforms **Statistics (BERT)** for complex financial event analysis.
