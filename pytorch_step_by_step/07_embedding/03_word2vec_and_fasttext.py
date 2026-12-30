"""
07_embedding / 03_word2vec_and_fasttext.py
원본 참고 / Original: 06_Embedding/예제 6.13~6.14 Word2Vec 모델 실습.ipynb,
                     예제 6.15~6.17 fastText OOV 모델 실습.ipynb

필요 패키지 / Required packages:
  uv pip install gensim Korpora konlpy

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/03_word2vec_and_fasttext.py --mode word2vec
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/03_word2vec_and_fasttext.py --mode fasttext
"""

import argparse
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


def run_word2vec() -> None:
    from Korpora import Korpora  # type: ignore
    from gensim.models import Word2Vec  # type: ignore
    from konlpy.tag import Okt  # type: ignore

    print("=== Word2Vec (Skip-gram) on NSMC ===")
    corpus = Korpora.load("nsmc")
    df = pd.DataFrame(corpus.test)
    tokenizer = Okt()
    tokens = [tokenizer.morphs(review) for review in df.text]

    model = Word2Vec(
        sentences=tokens,
        vector_size=128,
        window=5,
        min_count=1,
        sg=1,
        epochs=3,
        max_final_vocab=10000,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "word2vec.model"
    model.save(str(save_path))
    model = Word2Vec.load(str(save_path))
    print(f"Saved & reloaded: {save_path}")

    word = "연기"
    print(f"most_similar('{word}'):", model.wv.most_similar(word, topn=5))
    if "연기력" in model.wv:
        print(f"similarity('{word}', '연기력'): {model.wv.similarity(w1=word, w2='연기력'):.4f}")


def run_fasttext() -> None:
    from Korpora import Korpora  # type: ignore
    from gensim.models import FastText  # type: ignore

    print("\n=== fastText (Subword / OOV handling) on KorNLI ===")
    corpus = Korpora.load("kornli")
    texts = corpus.get_all_texts() + corpus.get_all_pairs()
    tokens = [sent.split() for sent in texts]

    model = FastText(
        sentences=tokens,
        vector_size=128,
        window=5,
        min_count=5,
        sg=1,
        max_final_vocab=20000,
        epochs=3,
        min_n=2,
        max_n=6,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "fasttext.model"
    model.save(str(save_path))
    print(f"Saved: {save_path}")

    oov_token = "사랑해요"
    oov_vec = model.wv[oov_token]
    print(f"'{oov_token}' in vocab? {oov_token in model.wv.key_to_index}")
    print("most_similar(oov_vec):", model.wv.most_similar(oov_vec, topn=5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["word2vec", "fasttext", "both"], default="both")
    args = parser.parse_args()
    if args.mode in ("word2vec", "both"):
        run_word2vec()
    if args.mode in ("fasttext", "both"):
        run_fasttext()


if __name__ == "__main__":
    main()
