"""
06_tokenizer / 03_english_nltk_and_spacy.py
원본 참고 / Original: 05_Tokenizer/예제 5.06~5.08 NLTK 실습.ipynb,
                     예제 5.09 spaCy 품사 태깅.ipynb

필요 패키지 / Required packages:
  uv pip install nltk spacy
  python -m spacy download en_core_web_sm

참고: NLTK 최신 버전(3.9+)은 punkt_tab, averaged_perceptron_tagger_eng 리소스를 사용합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/06_tokenizer/03_english_nltk_and_spacy.py
"""

import argparse


def run_nltk(sentence: str, download: bool) -> None:
    import nltk  # type: ignore
    from nltk import tag, tokenize  # type: ignore

    if download:
        for res in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
            nltk.download(res, quiet=True)

    print("=== 1. NLTK Tokenization & POS Tagging ===")
    word_tokens = tokenize.word_tokenize(sentence)
    sent_tokens = tokenize.sent_tokenize(sentence)
    pos = tag.pos_tag(word_tokens)
    print("word_tokens:", word_tokens)
    print("sent_tokens:", sent_tokens)
    print("pos tags   :", pos)


def run_spacy(sentence: str) -> None:
    import spacy  # type: ignore

    print("\n=== 2. spaCy POS Tagging (en_core_web_sm) ===")
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(sentence)
    for token in doc:
        print(f"  [{token.pos_:5s} - {token.tag_:3s}] : {token.text}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download required NLTK data")
    args = parser.parse_args()

    sentence = "Those who can imagine anything, can create the impossible."
    run_nltk(sentence, download=args.download)
    run_spacy(sentence)


if __name__ == "__main__":
    main()
