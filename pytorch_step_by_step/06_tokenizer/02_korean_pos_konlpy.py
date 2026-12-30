"""
06_tokenizer / 02_korean_pos_konlpy.py
원본 참고 / Original: 05_Tokenizer/예제 5.04~5.05 KoNLPy 토큰화.ipynb

필요 패키지 / Required packages:
  uv pip install konlpy   (+ Java JDK required by Kkma / Okt)

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/06_tokenizer/02_korean_pos_konlpy.py
"""

from konlpy.tag import Kkma, Okt  # type: ignore


def main() -> None:
    sentence = "무엇이든 상상할 수 있는 사람은 무엇이든 만들어 낼 수 있다."

    print("=== 1. Okt (Open Korean Text) ===")
    okt = Okt()
    print("명사 추출 (nouns)   :", okt.nouns(sentence))
    print("구 추출 (phrases)   :", okt.phrases(sentence))
    print("형태소 추출 (morphs):", okt.morphs(sentence))
    print("품사 태깅 (pos)     :", okt.pos(sentence))

    print("\n=== 2. Kkma ===")
    kkma = Kkma()
    print("명사 추출 (nouns)     :", kkma.nouns(sentence))
    print("문장 분리 (sentences) :", kkma.sentences(sentence))
    print("형태소 추출 (morphs)  :", kkma.morphs(sentence))
    print("품사 태깅 (pos)       :", kkma.pos(sentence))


if __name__ == "__main__":
    main()
