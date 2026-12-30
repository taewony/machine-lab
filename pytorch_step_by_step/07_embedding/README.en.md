# Stage 7: Embeddings & Sequence/Text Classification (`07_embedding`)

> **한국어 문서:** [README.md](README.md)  
> Original folders: [`torch_lab/06_Embedding/`](../../06_Embedding/) + NLP pipeline & RNN/LSTM/GRU sections of [`torch_lab/09_text_processing/`](../../09_text_processing/)

Covers N-grams & TF-IDF, **Skip-gram from scratch**, **Word2Vec & fastText (OOV)**, **RNN / LSTM / GRU sequence classification**, **1D TextCNN**, and completed real-time & multilingual sentiment templates.

## Files

| File | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|
| `text_utils.py` | Shared vocab/padding/NSMC/Word2Vec/train/eval helpers | 6.20–6.33 | `Korpora`, `konlpy`, `gensim` |
| `01_ngram_and_tfidf.py` | N-grams & TF-IDF | 6.01–6.02 | `nltk`, `scikit-learn` (optional) |
| `02_skipgram_from_scratch.py` | PyTorch Skip-gram + cosine similarity | 6.03–6.12 | `Korpora`, `konlpy` |
| `03_word2vec_and_fasttext.py` | Gensim Word2Vec & fastText OOV | 6.13–6.17 | `gensim`, `Korpora`, `konlpy` |
| `04_nlp_pipeline_and_challenges.py` | 5-step pipeline, real-time & multilingual analyzers | 09_text 01, 02, 18, 19 | None |
| `05_rnn_lstm_gru_basics.py` | Bi-RNN/Bi-LSTM (`proj_size`), toy RNN vs LSTM vs GRU | 6.18–6.19, 09_text 03–09, 15, 17 | None |
| `06_nsmc_rnn_lstm_classifier.py` | NSMC classifier (`--use-word2vec` flag) | 6.20–6.30 merged | `Korpora`, `konlpy`, `gensim` |
| `07_cnn_text_classifier.py` | 2D CNN shape check + 1D TextCNN classifier | 6.31–6.33 | `Korpora`, `konlpy`, `gensim` |

## Key Fixes & Merges
- Eliminated duplicate `DataLoader` cells and repeated training boilerplate across Ex 6.20–6.33 via `text_utils.py`.
- Merged `09_text_processing` NLP/RNN/LSTM/GRU code here (and BERT/Seq2Seq into `08_transformer/`); dropped duplicate font setup & commented `pip install` files.
- Fixed in-place `special_tokens` mutation in `build_vocab`, OOV `KeyError` in Word2Vec loading, missing `criterion` in the GRU example, `torch.flatten(x)` → `torch.flatten(x, 1)` in Ex 6.31, and **`MaxPool1d` kernel size `max_length - size + 1`** in Ex 6.32–6.33.
- Completed TODO skeletons for `RealTimeSentimentMonitor` and `MultilingualSentimentAnalyzer`.
