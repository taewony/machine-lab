# Stage 6: Tokenization (`06_tokenizer`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/05_Tokenizer/`](../../05_Tokenizer/) (12 notebooks → 5 merged `.py` scripts)

Covers word/character/jamo tokenization, **KoNLPy (Okt, Kkma)**, **NLTK & spaCy**, **SentencePiece BPE**, and **Hugging Face `tokenizers` WordPiece**.

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|---|
| 1 | `01_basic_and_jamo_tokenization.py` | Word, char, Korean jamo splitting | 5.01–5.03 | `jamo` (optional) |
| 2 | `02_korean_pos_konlpy.py` | Okt / Kkma morphological analysis & POS | 5.04–5.05 | `konlpy` (+JDK) |
| 3 | `03_english_nltk_and_spacy.py` | NLTK / spaCy tokenization & POS tagging | 5.06–5.09 | `nltk`, `spacy` |
| 4 | `04_sentencepiece_bpe_pipeline.py` | Petition corpus → BPE train, encode, vocab | 5.10–5.14 | `Korpora`, `sentencepiece` |
| 5 | `05_wordpiece_pipeline.py` | WordPiece train, save, encode & decode | 5.15–5.16 | `tokenizers` |

## Optional Package Setup

```powershell
uv pip install jamo konlpy nltk spacy Korpora sentencepiece tokenizers
uv run --no-sync python -m spacy download en_core_web_sm
```

## Key Merges & Fixes
- Merged duplicate corpus loading across Ex 5.10–5.14 into one `prepare_corpus()` helper.
- Unified paths under `pytorch_step_by_step/data/` and `outputs/models/`.
- Updated WordPiece to pass `WordPieceTrainer` + explicit `unk_token="[UNK]"`, and added NLTK 3.9+ resource names (`punkt_tab`, `averaged_perceptron_tagger_eng`).
