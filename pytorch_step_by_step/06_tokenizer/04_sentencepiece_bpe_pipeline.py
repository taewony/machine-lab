"""
06_tokenizer / 04_sentencepiece_bpe_pipeline.py
원본 참고 / Original: 05_Tokenizer/예제 5.10~5.14 (Korpora 청원 데이터 → BPE 학습 → 토큰화 → 어휘 사전)
병합 / Merged:
- 청원 데이터 2회 로드 중복 제거 및 공용 data/corpus.txt, outputs/models/ 경로 사용.
- BPE 학습 → 인코딩/디코딩 → 어휘 사전 조회를 단일 파이프라인으로 통합.

필요 패키지 / Required packages:
  uv pip install Korpora sentencepiece

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/06_tokenizer/04_sentencepiece_bpe_pipeline.py
"""

from pathlib import Path

from Korpora import Korpora  # type: ignore
from sentencepiece import SentencePieceProcessor, SentencePieceTrainer  # type: ignore

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "korean_petitions_corpus.txt"
MODEL_PREFIX = BASE_DIR / "outputs" / "models" / "petition_bpe"
MODEL_PATH = MODEL_PREFIX.with_suffix(".model")


def prepare_corpus(path: Path) -> Path:
    if path.exists():
        print(f"Using cached corpus: {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    corpus = Korpora.load("korean_petitions")
    petition = corpus.train[0]
    print("=== Sample Petition (ex 5.10) ===")
    print(f"  기간   : {petition.begin} ~ {petition.end}")
    print(f"  동의수 : {petition.num_agree} | 범주: {petition.category}")
    print(f"  제목   : {petition.title}")
    print(f"  본문   : {petition.text[:40]}...")

    texts = corpus.get_all_texts()
    with path.open("w", encoding="utf-8") as f:
        for text in texts:
            f.write(text.replace("\n", " ") + "\n")
    print(f"Saved corpus ({len(texts):,} lines) -> {path}")
    return path


def train_bpe(corpus_path: Path, model_prefix: Path, vocab_size: int = 8000) -> Path:
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    SentencePieceTrainer.Train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
    )
    print(f"Trained SentencePiece BPE model -> {model_prefix}.model")
    return model_prefix.with_suffix(".model")


def main() -> None:
    prepare_corpus(CORPUS_PATH)
    if not MODEL_PATH.exists():
        train_bpe(CORPUS_PATH, MODEL_PREFIX, vocab_size=8000)

    tokenizer = SentencePieceProcessor()
    tokenizer.load(str(MODEL_PATH))

    sentence = "안녕하세요, 토크나이저가 잘 학습되었군요!"
    sentences = ["이렇게 입력값을 리스트로 받아서", "쉽게 토크나이저를 사용할 수 있답니다"]

    print("\n=== BPE Tokenization & Encoding ===")
    print("single pieces :", tokenizer.encode_as_pieces(sentence))
    print("batch pieces  :", tokenizer.encode_as_pieces(sentences))
    enc_single = tokenizer.encode_as_ids(sentence)
    enc_batch = tokenizer.encode_as_ids(sentences)
    print("single ids    :", enc_single)
    print("batch ids     :", enc_batch)
    print("decoded ids   :", tokenizer.decode_ids(enc_batch))
    print("decoded pieces:", tokenizer.decode_pieces(tokenizer.encode_as_pieces(sentences)))

    print("\n=== Vocabulary Inspection ===")
    vocab = {idx: tokenizer.id_to_piece(idx) for idx in range(tokenizer.get_piece_size())}
    print("first 10 items:", list(vocab.items())[:10])
    print("vocab size    :", len(vocab))


if __name__ == "__main__":
    main()
