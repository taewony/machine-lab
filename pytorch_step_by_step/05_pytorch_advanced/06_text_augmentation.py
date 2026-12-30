"""
05_pytorch_advanced / 06_text_augmentation.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.10~4.15 텍스트 데이터 증강 실습.ipynb
수정 사항 / Improvement:
- 루트 .venv에 nlpaug/transformers/nltk가 없어도 모든 핵심 증강 기법을 즉시 체험할 수 있도록
  순수 Python 기반의 문자 삭제, 단어 스왑, 동의어 치환, 예약어 보호 치환을 구현했습니다.
- 실제 사전학습 모델 기반 증강(BERT 삽입, 역번역)을 쓰고 싶을 때의 nlpaug 예시도 주석으로 안내합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/06_text_augmentation.py
"""

import random


TEXTS = [
    "Those who can imagine anything, can create the impossible.",
    "We can only see a short distance ahead, but we can see plenty there that needs to be done.",
    "If a machine is expected to be infallible, it cannot also be intelligent.",
]

SIMPLE_SYNONYMS = {
    "imagine": ["envision", "picture", "dream"],
    "create": ["build", "invent", "make"],
    "impossible": ["unthinkable", "unachievable"],
    "short": ["brief", "small"],
    "plenty": ["much", "lots"],
    "machine": ["computer", "system"],
    "expected": ["assumed", "supposed"],
    "intelligent": ["smart", "clever"],
}

RESERVED_GROUPS = [["can", "can't", "cannot", "could"]]


def random_char_delete(text: str, p: float = 0.15, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    out_words = []
    for word in text.split():
        if len(word) <= 3:
            out_words.append(word)
            continue
        chars = [c for c in word if rng.random() > p]
        out_words.append("".join(chars) if chars else word)
    return " ".join(out_words)


def random_word_swap(text: str, n_swaps: int = 2, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    words = text.split()
    if len(words) < 2:
        return text
    for _ in range(n_swaps):
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


def synonym_replace(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    out_words = []
    for word in text.split():
        clean = word.strip(".,!?;:").lower()
        if clean in SIMPLE_SYNONYMS:
            punct = word[len(clean):]
            out_words.append(rng.choice(SIMPLE_SYNONYMS[clean]) + punct)
        else:
            out_words.append(word)
    return " ".join(out_words)


def reserved_token_aug(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    out_words = []
    for word in text.split():
        replaced = word
        for group in RESERVED_GROUPS:
            if word.lower() in group:
                candidates = [t for t in group if t != word.lower()]
                replaced = rng.choice(candidates)
                break
        out_words.append(replaced)
    return " ".join(out_words)


def show_examples(title: str, fn) -> None:
    print(f"\n=== {title} ===")
    for t in TEXTS:
        print(f"  src: {t}")
        print(f"  dst: {fn(t)}")


def main() -> None:
    rng = random.Random(42)
    show_examples("1. Random Character Deletion (like RandomCharAug)", lambda s: random_char_delete(s, rng=rng))
    show_examples("2. Random Word Swap (like RandomWordAug)", lambda s: random_word_swap(s, rng=rng))
    show_examples("3. Synonym Replacement (like SynonymAug)", lambda s: synonym_replace(s, rng=rng))
    show_examples("4. Reserved Token Swap (like ReservedAug)", lambda s: reserved_token_aug(s, rng=rng))

    print("\n--- Optional nlpaug / Transformers note ---")
    print("For ContextualWordEmbsAug (BERT) or BackTranslationAug (WMT19), install optional packages:")
    print("  pip install nlpaug transformers sacremoses nltk requests")


if __name__ == "__main__":
    main()
