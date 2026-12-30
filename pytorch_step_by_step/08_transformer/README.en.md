# Stage 8: Transformers & Pretrained Language Models (`08_transformer`)

> **한국어 문서:** [README.md](README.md)  
> Original folders: [`torch_lab/07_transformer/`](../../07_transformer/) + BERT & Seq2Seq modules from [`torch_lab/09_text_processing/`](../../09_text_processing/)

Covers Self-Attention fundamentals, **Positional Encoding**, **LSTM & Transformer Seq2Seq**, **BERT / KoELECTRA fine-tuning**, **GPT-2 generation & CoLA classification**, and **BART / T5 summarization**.

## Files

| File | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|
| `hf_utils.py` | Shared model tree, `split_dataframe`, cls train/eval | 7.15–7.30 | None |
| `01_self_attention_fundamentals.py` | Q/K/V Self-Attention, `nn.MultiheadAttention`, diagram | 01–04, 06, 07, 12(Ex1–2) | None |
| `02_positional_encoding.py` | Sinusoidal positional encoding & heatmap | Ex 7.01 | None |
| `03_seq2seq_lstm_and_transformer.py` | LSTM Seq2Seq + `nn.Transformer` masks & greedy decode | 09_text 13, Ex 7.02–7.08 | None |
| `04_bert_sentiment_and_transfer.py` | BERT sentiment + FE vs FT + ResNet-18/ViT | 08–11, 12(Ex3–4,6), 09_text 12 | `transformers`, `timm` |
| `05_gpt2_generation_and_cola.py` | GPT-2 structure, generation, GLUE CoLA fine-tuning | Ex 7.09–7.14 | `transformers`, `datasets` |
| `06_nsmc_bert_and_koelectra.py` | NSMC classification (`--model bert\|koelectra`) | Ex 7.15–7.17, 7.24–7.25 | `transformers`, `Korpora` |
| `07_bart_summarization.py` | BART news summarization + ROUGE-2 | Ex 7.18–7.23 | `transformers`, `datasets`, `evaluate`, `rouge_score` |
| `08_t5_summarization.py` | T5 summarization + beam search | Ex 7.26–7.30 | `transformers`, `datasets`, `sentencepiece` |

## Key Merges & Modern API Fixes
- Merged 4× duplicate BERT sentiment scripts into `04_bert_sentiment_and_transfer.py`, and unified BERT & KoELECTRA NSMC scripts under `--model`.
- Replaced discontinued `torchtext.datasets.CoLA` with `datasets.load_dataset("nyu-mll/glue", "cola")`, replaced `np.split(df, ...)` with `iloc` slicing, removed deprecated `pad_to_max_length=True`, updated `ResNet-18` to `weights=`, and applied `weights_only=True` on `torch.load`.
- Dropped duplicate Colab font setup script (use `01_intro/05_matplotlib_korean_font.py`).
