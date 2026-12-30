# 8단계: 트랜스포머 & 사전학습 언어 모델 (`08_transformer`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/07_transformer/`](../../07_transformer/) + [`torch_lab/09_text_processing/`](../../09_text_processing/) (BERT 감성분석, LSTM Seq2Seq 통합)

Self-Attention 원리부터 **Positional Encoding, LSTM/Transformer Seq2Seq**, **BERT/KoELECTRA 미세조정**, **GPT-2 생성 및 CoLA 분류**, **BART/T5 요약**까지 깔끔하게 병합했습니다.

## 파일 구성

| 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|
| `hf_utils.py` | 공통 모델 트리, `split_dataframe`, 분류 학습/평가 루프 | 7.15~7.30 공통화 | 없음 |
| `01_self_attention_fundamentals.py` | Self-Attention Q/K/V, `nn.MultiheadAttention`, 다이어그램 | 01~04, 06, 07, 12(연습1·2) | 없음 |
| `02_positional_encoding.py` | Sinusoidal 위치 인코딩 & 히트맵 | 예제 7.01 | 없음 |
| `03_seq2seq_lstm_and_transformer.py` | LSTM Seq2Seq + `nn.Transformer` 마스크/greedy decode | 09_text 13, 예제 7.02~7.08 | 없음 |
| `04_bert_sentiment_and_transfer.py` | BERT 감성분석 + FE vs FT + ResNet-18/ViT 전이학습 | 08~11, 12(연습3·4·6), 09_text 12 | `transformers`, `timm` |
| `05_gpt2_generation_and_cola.py` | GPT-2 구조, 생성 파이프라인, GLUE CoLA 미세조정 | 예제 7.09~7.14 | `transformers`, `datasets` |
| `06_nsmc_bert_and_koelectra.py` | NSMC 분류 (`--model bert\|koelectra`) | 예제 7.15~7.17, 7.24~7.25 | `transformers`, `Korpora` |
| `07_bart_summarization.py` | BART 뉴스 요약 + ROUGE-2 평가 | 예제 7.18~7.23 | `transformers`, `datasets`, `evaluate`, `rouge_score` |
| `08_t5_summarization.py` | T5 뉴스 요약 + Beam Search 생성 | 예제 7.26~7.30 | `transformers`, `datasets`, `sentencepiece` |

## 원본 대비 주요 병합·수정 사항
- **4회 중복된 BERT 감성 분석 통합**: `07_transformer/08`, `10`, `12(연습3)`, `09_text_processing/12` → `04_bert_sentiment_and_transfer.py`.
- **NSMC 분류 코드 통합**: BERT와 KoELECTRA의 동일 학습 코드를 `--model` 옵션 하나로 병합.
- **최신 API & 버그 수정**:
  - 단종된 `torchtext.datasets.CoLA` → `datasets.load_dataset("nyu-mll/glue", "cola")`.
  - `np.split(df, ...)` → `split_dataframe(df)` (`iloc` 슬라이싱).
  - `pad_to_max_length=True` 제거, `models.resnet18(pretrained=True)` → `weights=ResNet18_Weights.DEFAULT`.
  - `torch.load`에 `map_location=device, weights_only=True` 적용.
  - 중복 한글 폰트 스크립트(`05`) 제거 (`01_intro/05_matplotlib_korean_font.py` 사용).
