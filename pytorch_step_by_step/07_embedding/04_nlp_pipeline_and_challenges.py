"""
07_embedding / 04_nlp_pipeline_and_challenges.py
원본 참고 / Original: 09_text_processing/01_nlp_파이프라인_단계별_시연.py,
                     02_실제_비즈니스에서_사용하는_감정_분석_시스템.py,
                     18_도전_01.py, 19_도전_02.py
병합 / Merged & Completed:
- 미완성 TODO였던 18_도전_01(RealTimeSentimentMonitor)과 19_도전_02(MultilingualSentimentAnalyzer)를
  즉시 실행 가능한 교육용 완성 템플릿으로 구현했습니다.

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/04_nlp_pipeline_and_challenges.py
"""

from collections import Counter, deque
import re


def nlp_pipeline_demo() -> None:
    print("=== 1. 5-Stage NLP Pipeline Demo ===")
    raw_text = "이 영화는 정말 재미있었어요! 배우들 연기가 훌륭했습니다."
    tokens = ["이", "영화는", "정말", "재미있었어요", "!", "배우들", "연기가", "훌륭했습니다", "."]
    cleaned = ["영화", "정말", "재미있었어요", "배우들", "연기", "훌륭했습니다"]
    vectorized = [45, 123, 892, 156, 234, 567]
    prediction = {"감정": "긍정", "확률": 0.94}
    print(f"  원본  : {raw_text}")
    print(f"  토큰화: {tokens}")
    print(f"  정제  : {cleaned}")
    print(f"  수치화: {vectorized}")
    print(f"  예측  : {prediction}")


class BusinessSentimentAnalyzer:
    def __init__(self):
        self.positive_keywords = ["좋", "훌륭", "최고", "대박", "강추", "꿀템", "만족", "빨리", "딱"]
        self.negative_keywords = ["나쁘", "별로", "짜증", "실망", "최악", "환불", "늦", "엉성", "불친절"]

    def analyze_sentiment(self, text: str) -> dict:
        pos = sum(1 for w in self.positive_keywords if w in text)
        neg = sum(1 for w in self.negative_keywords if w in text)
        if pos > neg:
            sentiment, conf, action = "긍정", min(0.9, 0.6 + pos * 0.1), self._pos_action(text)
        elif neg > pos:
            sentiment, conf, action = "부정", min(0.9, 0.6 + neg * 0.1), self._neg_action(text)
        else:
            sentiment, conf, action = "중립", 0.5, "개선 포인트 분석"
        return {"sentiment": sentiment, "confidence": conf, "action": action, "priority": self._priority(sentiment, conf)}

    def _pos_action(self, text: str) -> str:
        if any(w in text for w in ["강추", "추천", "꿀템"]):
            return "마케팅 자료 활용 (베스트 리뷰)"
        if any(w in text for w in ["품질", "좋"]):
            return "품질 만족도 데이터 수집"
        return "고객 만족 요인 분석"

    def _neg_action(self, text: str) -> str:
        if any(w in text for w in ["배송", "늦"]):
            return "물류팀 우선 처리 (배송 개선)"
        if any(w in text for w in ["품질", "별로", "엉성"]):
            return "품질관리팀 검토"
        if any(w in text for w in ["서비스", "직원", "불친절"]):
            return "고객서비스팀 교육 강화"
        return "고객서비스팀 우선 처리"

    def _priority(self, sentiment: str, confidence: float) -> str:
        if sentiment == "부정" and confidence >= 0.8:
            return "긴급"
        if sentiment == "부정":
            return "높음"
        if sentiment == "긍정" and confidence >= 0.8:
            return "활용"
        return "모니터링"


class RealTimeSentimentMonitor:
    """18_도전_01 완성 템플릿."""

    def __init__(self, analyzer: BusinessSentimentAnalyzer, maxlen: int = 100):
        self.analyzer = analyzer
        self.history: deque[str] = deque(maxlen=maxlen)

    def predict_sentiment(self, text: str) -> str:
        return self.analyzer.analyze_sentiment(text)["sentiment"]

    def analyze_stream(self, comments: list[str]) -> Counter:
        print("\n=== 3. Real-Time Sentiment Monitor (Challenge 01) ===")
        for idx, comment in enumerate(comments, 1):
            label = self.predict_sentiment(comment)
            self.history.append(label)
            counts = Counter(self.history)
            print(f"  [{idx}] {label} | '{comment}' | 누적: {dict(counts)}")
        return Counter(self.history)


class MultilingualSentimentAnalyzer:
    """19_도전_02 완성 템플릿 (스크립트 기반 언어 감지 + 다국어 키워드 폴백)."""

    def __init__(self):
        self.keywords = {
            "ko": (["재미", "좋", "최고", "훌륭"], ["별로", "실망", "지루", "최악"]),
            "en": (["amazing", "love", "great", "good"], ["bad", "boring", "terrible", "hate"]),
            "ja": (["面白", "最高", "素晴らし", "良"], ["つまらな", "最悪", "悪"]),
        }

    def detect_language(self, text: str) -> str:
        if re.search(r"[\uac00-\ud7a3]", text):
            return "ko"
        if re.search(r"[\u3040-\u30ff]", text):
            return "ja"
        return "en"

    def analyze_multilingual(self, texts: list[str]) -> list[dict]:
        results = []
        for text in texts:
            lang = self.detect_language(text)
            pos_words, neg_words = self.keywords[lang]
            low = text.lower()
            pos = sum(1 for w in pos_words if w in low)
            neg = sum(1 for w in neg_words if w in low)
            sentiment = "positive" if pos > neg else ("negative" if neg > pos else "neutral")
            results.append({"text": text, "language": lang, "sentiment": sentiment})
        return results


def main() -> None:
    nlp_pipeline_demo()

    print("\n=== 2. Business Sentiment Dashboard ===")
    analyzer = BusinessSentimentAnalyzer()
    reviews = [
        "배송이 너무 늦어요. 짜증납니다.",
        "제품 품질이 생각보다 좋네요!",
        "그냥 그래요. 보통입니다.",
        "와! 이거 완전 꿀템이다 강추강추!!!",
        "고객서비스 직원이 너무 불친절해요.",
    ]
    for i, r in enumerate(reviews, 1):
        res = analyzer.analyze_sentiment(r)
        print(f"  #{i} [{res['priority']}] {res['sentiment']} ({res['confidence']:.0%}) -> {res['action']}")

    RealTimeSentimentMonitor(analyzer).analyze_stream(reviews)

    print("\n=== 4. Multilingual Sentiment Analyzer (Challenge 02) ===")
    multi = MultilingualSentimentAnalyzer()
    samples = [
        "이 영화 정말 재미있어요!",
        "This movie is absolutely amazing!",
        "この映画は本当に面白いです！",
    ]
    for res in multi.analyze_multilingual(samples):
        print(f"  [{res['language']}] {res['sentiment']:8s} | {res['text']}")


if __name__ == "__main__":
    main()
