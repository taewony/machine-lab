# 7단계: 임베딩 & 시퀀스/텍스트 분류 (`07_embedding`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/06_Embedding/`](../../06_Embedding/) + [`torch_lab/09_text_processing/`](../../09_text_processing/) (NLP 파이프라인, RNN/LSTM/GRU, 도전 01·02 통합)

N-gram/TF-IDF부터 **Skip-gram 직접 구현, Word2Vec, fastText(OOV)**, **RNN/LSTM/GRU 감성 분류**, **Word2Vec 기반 1D TextCNN**, 그리고 완성된 **실시간·다국어 감성 분석 템플릿**까지 한곳에 정리했습니다.

## 파일 구성

| 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|
| `text_utils.py` | 공통 `build_vocab`, `pad_sequences`, NSMC/Word2Vec 로더, 학습·평가 루프 | 6.20~6.33 공통화 | `Korpora`, `konlpy`, `gensim` |
| `01_ngram_and_tfidf.py` | N-gram, TF-IDF 행렬 | 6.01~6.02 | `nltk`, `scikit-learn` (선택) |
| `02_skipgram_from_scratch.py` | PyTorch Skip-gram + 코사인 유사도 | 6.03~6.12 | `Korpora`, `konlpy` |
| `03_word2vec_and_fasttext.py` | Gensim Word2Vec & fastText OOV | 6.13~6.17 | `gensim`, `Korpora`, `konlpy` |
| `04_nlp_pipeline_and_challenges.py` | NLP 5단계 파이프라인, 실시간/다국어 감성 분석 | 09_text 01, 02, 18, 19 | 없음 |
| `05_rnn_lstm_gru_basics.py` | 양방향 RNN/LSTM(`proj_size`), 토이 RNN vs LSTM vs GRU | 6.18~6.19, 09_text 03~09, 15, 17 | 없음 |
| `06_nsmc_rnn_lstm_classifier.py` | NSMC 문장 분류 (`--use-word2vec` 옵션) | 6.20~6.30 통합 | `Korpora`, `konlpy`, `gensim` |
| `07_cnn_text_classifier.py` | 2D CNN 구조 확인 + 1D TextCNN 분류 | 6.31~6.33 | `Korpora`, `konlpy`, `gensim` |

## 원본 대비 주요 버그 수정·병합
- **중복 제거**: `6.20~6.33`의 반복된 `DataLoader` 중복 셀, 전처리, 학습 루프를 `text_utils.py`로 단일화.
- **09_text_processing 통합**: BERT·Seq2Seq는 `08_transformer/`로, 나머지는 이 폴더(`04`, `05`)로 통합. `10`, `11`(주석 `pip install`) 및 `14`, `16`(중복 폰트 설치) 제거.
- **실제 버그 수정**:
  - `build_vocab`: `special_tokens` 인자를 직접 변경하던 버그 수정.
  - `load_word2vec_matrix`: Word2Vec 어휘에 없는 토큰의 `KeyError` 방지.
  - `09_text_processing/09` GRU 예제: `criterion` 미정의 `NameError` 수정.
  - `예제 6.31`: `torch.flatten(x)` → `torch.flatten(x, 1)`로 배치 차원 보존.
  - `예제 6.32~6.33`: `MaxPool1d` 커널 크기를 `max_length - size - 1` → **`max_length - size + 1`**로 수정.
  - `18_도전_01`, `19_도전_02`: 미완성 TODO를 바로 실행 가능한 교육용 템플릿으로 완성.
