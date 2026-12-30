"""
06_tokenizer / 05_wordpiece_pipeline.py
원본 참고 / Original: 05_Tokenizer/예제 5.15 워드피스 토크나이저 학습.ipynb,
                     예제 5.16 워드피스 토큰화.ipynb
선행 파일 / Prerequisite: 04_sentencepiece_bpe_pipeline.py (data/korean_petitions_corpus.txt 생성)

필요 패키지 / Required packages:
  uv pip install tokenizers

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/06_tokenizer/05_wordpiece_pipeline.py
"""

from pathlib import Path

from tokenizers import Tokenizer  # type: ignore
from tokenizers.decoders import WordPiece as WordPieceDecoder  # type: ignore
from tokenizers.models import WordPiece  # type: ignore
from tokenizers.normalizers import NFD, Lowercase, Sequence  # type: ignore
from tokenizers.pre_tokenizers import Whitespace  # type: ignore
from tokenizers.trainers import WordPieceTrainer  # type: ignore

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "korean_petitions_corpus.txt"
MODEL_PATH = BASE_DIR / "outputs" / "models" / "petition_wordpiece.json"


def train_wordpiece(corpus_path: Path, model_path: Path, vocab_size: int = 8000) -> Tokenizer:
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found: {corpus_path}\n"
            "Run 04_sentencepiece_bpe_pipeline.py first to download/create it."
        )

    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = Sequence([NFD(), Lowercase()])
    tokenizer.pre_tokenizer = Whitespace()

    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
    )
    tokenizer.train([str(corpus_path)], trainer=trainer)
    tokenizer.decoder = WordPieceDecoder()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(model_path))
    print(f"Saved WordPiece tokenizer -> {model_path}")
    return tokenizer


def main() -> None:
    if MODEL_PATH.exists():
        tokenizer = Tokenizer.from_file(str(MODEL_PATH))
        tokenizer.decoder = WordPieceDecoder()
    else:
        tokenizer = train_wordpiece(CORPUS_PATH, MODEL_PATH)

    sentence = "안녕하세요, 토크나이저가 잘 학습되었군요!"
    sentences = ["이렇게 입력값을 리스트로 받아서", "쉽게 토크나이저를 사용할 수 있답니다"]

    enc_single = tokenizer.encode(sentence)
    enc_batch = tokenizer.encode_batch(sentences)

    print(f"Encoding type : {type(enc_single).__name__}")
    print("single tokens :", enc_single.tokens)
    print("batch tokens  :", [e.tokens for e in enc_batch])
    print("single ids    :", enc_single.ids)
    print("batch ids     :", [e.ids for e in enc_batch])
    print("decoded       :", tokenizer.decode(enc_single.ids))


if __name__ == "__main__":
    main()
