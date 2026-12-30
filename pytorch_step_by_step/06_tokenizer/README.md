# 6단계: 토크나이저 (`06_tokenizer`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/05_Tokenizer/`](../../05_Tokenizer/) (노트북 12개 → 독립 `.py` 5개)

단어·글자·자소 분리부터 **KoNLPy(Okt, Kkma)**, **NLTK / spaCy**, **SentencePiece BPE**, **Hugging Face `tokenizers` WordPiece**까지 토큰화 기법을 단계별로 정리했습니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|---|
| 1 | `01_basic_and_jamo_tokenization.py` | 공백/글자/자소 토큰화 | 5.01~5.03 | `jamo` (선택) |
| 2 | `02_korean_pos_konlpy.py` | Okt / Kkma 형태소·품사 태깅 | 5.04~5.05 | `konlpy` (+JDK) |
| 3 | `03_english_nltk_and_spacy.py` | NLTK / spaCy 영문 토큰화·품사 | 5.06~5.09 | `nltk`, `spacy` |
| 4 | `04_sentencepiece_bpe_pipeline.py` | 청원 데이터 → BPE 학습·인코딩·어휘 사전 | 5.10~5.14 | `Korpora`, `sentencepiece` |
| 5 | `05_wordpiece_pipeline.py` | WordPiece 학습·저장·인코딩/디코딩 | 5.15~5.16 | `tokenizers` |

## 선택 패키지 설치 안내

```powershell
uv pip install jamo konlpy nltk spacy Korpora sentencepiece tokenizers
uv run --no-sync python -m spacy download en_core_web_sm
```

## 원본 대비 주요 병합·개선 사항
- **중복 제거**: `5.10`과 `5.11`에서 청원 데이터를 두 번 로드하던 코드를 단일 `prepare_corpus()`로 통합.
- **경로 통일**: `../datasets/corpus.txt`, `../models/` 대신 `pytorch_step_by_step/data/`와 `outputs/models/` 사용.
- **최신 API 반영**: `WordPieceTrainer`와 `special_tokens`, `unk_token="[UNK]"`를 명시하고 NLTK 3.9+ 리소스(`punkt_tab`, `averaged_perceptron_tagger_eng`) 지원.
