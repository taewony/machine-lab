"""
06_tokenizer / 01_basic_and_jamo_tokenization.py
원본 참고 / Original: 05_Tokenizer/예제 5.01~5.02 단어 및 글자 토큰화.ipynb,
                     예제 5.03 자소 단위 토큰화.ipynb

필요 패키지 / Optional dependency (for jamo section):
  uv pip install jamo

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/06_tokenizer/01_basic_and_jamo_tokenization.py
"""


def main() -> None:
    review = "현실과 구분 불가능한 cg. 시각적 즐거움은 최고! 더불어 ost는 더더욱 최고!!"

    print("=== 1. Word-level (Whitespace) Tokenization ===")
    word_tokens = review.split()
    print(f"count={len(word_tokens)} -> {word_tokens}")

    print("\n=== 2. Character-level Tokenization ===")
    char_tokens = list(review)
    print(f"count={len(char_tokens)} -> {char_tokens[:25]} ...")

    print("\n=== 3. Jamo-level Tokenization (Korean sub-character) ===")
    try:
        from jamo import h2j, j2hcj  # type: ignore

        decomposed = j2hcj(h2j(review))
        jamo_tokens = list(decomposed)
        print(f"count={len(jamo_tokens)} -> {jamo_tokens[:35]} ...")
    except ImportError:
        print("jamo package not installed. Install with: uv pip install jamo")


if __name__ == "__main__":
    main()
