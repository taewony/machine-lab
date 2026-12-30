"""
07_embedding / 01_ngram_and_tfidf.py
원본 참고 / Original: 06_Embedding/예제 6.01 N-gram.ipynb, 예제 6.02 TF-IDF 계산.ipynb

선택 패키지 / Optional packages:
  uv pip install nltk scikit-learn

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/01_ngram_and_tfidf.py
"""


def make_ngrams(sentence: str, n: int) -> list[tuple[str, ...]]:
    words = sentence.split()
    return list(zip(*[words[i:] for i in range(n)]))


def main() -> None:
    sentence = "안녕하세요 만나서 진심으로 반가워요"
    print("=== 1. N-grams (Pure Python) ===")
    for n in (1, 2, 3):
        print(f"  {n}-gram: {make_ngrams(sentence, n)}")

    try:
        import nltk  # type: ignore

        print("\n=== 1b. N-grams (NLTK cross-check) ===")
        for n in (1, 2, 3):
            print(f"  {n}-gram: {list(nltk.ngrams(sentence.split(), n))}")
    except ImportError:
        print("(nltk not installed; pure Python output shown above)")

    print("\n=== 2. TF-IDF Vectorization ===")
    corpus = [
        "That movie is famous movie",
        "I like that actor",
        "I don't like that actor",
    ]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

        vec = TfidfVectorizer()
        matrix = vec.fit_transform(corpus)
        print("vocabulary:\n", vec.vocabulary_)
        print("matrix shape:", matrix.shape)
        print("matrix:\n", matrix.toarray().round(3))
    except ImportError:
        print("scikit-learn not installed. Install with: uv pip install scikit-learn")


if __name__ == "__main__":
    main()
