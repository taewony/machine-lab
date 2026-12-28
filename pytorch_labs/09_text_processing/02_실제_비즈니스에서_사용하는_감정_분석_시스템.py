"""
학생 실습 파일
원본 노트북 셀: 87
실습 단위: 실제 비즈니스에서 사용하는 감정 분석 시스템

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import random
from collections import Counter

class BusinessSentimentAnalyzer:
    #실제 비즈니스에서 사용하는 감정 분석 시스템

    def __init__(self):
        # 감정 분석 모델 (실제로는 훈련된 LSTM 모델)
        self.positive_keywords = ['좋', '훌륭', '최고', '대박', '강추', '꿀템', '만족']
        self.negative_keywords = ['나쁘', '별로', '짜증', '실망', '최악', '환불']

    def analyze_sentiment(self, text):
        #텍스트의 감정을 분석하고 비즈니스 액션 제안
        # 간단한 키워드 기반 분석 (실제로는 LSTM 모델 사용)
        positive_count = sum(1 for word in self.positive_keywords if word in text)
        negative_count = sum(1 for word in self.negative_keywords if word in text)

        if positive_count > negative_count:
            sentiment = "긍정"
            confidence = min(0.9, 0.6 + positive_count * 0.1)
            action = self._get_positive_action(text)
        elif negative_count > positive_count:
            sentiment = "부정"
            confidence = min(0.9, 0.6 + negative_count * 0.1)
            action = self._get_negative_action(text)
        else:
            sentiment = "중립"
            confidence = 0.5
            action = "개선 포인트 분석"

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'action': action,
            'priority': self._get_priority(sentiment, confidence)
        }

    def _get_positive_action(self, text):
        #긍정 리뷰에 대한 비즈니스 액션
        if any(word in text for word in ['강추', '추천', '꿀템']):
            return "마케팅 자료로 활용 (베스트 리뷰)"
        elif any(word in text for word in ['품질', '좋네요']):
            return "품질 만족도 데이터 수집"
        else:
            return "고객 만족도 향상 요인 분석"

    def _get_negative_action(self, text):
        #부정 리뷰에 대한 비즈니스 액션
        if any(word in text for word in ['배송', '늦어요']):
            return "물류팀 우선 처리 (배송 개선)"
        elif any(word in text for word in ['품질', '별로']):
            return "품질관리팀 검토 필요"
        elif any(word in text for word in ['서비스', '직원']):
            return "고객서비스팀 교육 강화"
        else:
            return "고객서비스팀 우선 처리"

    def _get_priority(self, sentiment, confidence):
        """우선순위 결정"""
        if sentiment == "부정" and confidence > 0.8:
            return "긴급"
        elif sentiment == "부정":
            return "높음"
        elif sentiment == "긍정" and confidence > 0.8:
            return "활용"
        else:
            return "모니터링"

def business_sentiment_demo():
    """실제 비즈니스 시나리오 데모"""
    print("실시간 고객 리뷰 감정 분석 시스템")
    print("=" * 60)

    analyzer = BusinessSentimentAnalyzer()

    # 실제 고객 리뷰 데이터
    reviews = [
        "배송이 너무 늦어요. 짜증납니다.",           # 부정 (배송 문제)
        "제품 품질이 생각보다 좋네요!",            # 긍정 (품질 만족)
        "그냥 그래요. 딱히 나쁘지도 좋지도 않아요.",    # 중립 (보통)
        "와! 이거 완전 꿀템이다 강추강추!!!",        # 긍정 (강한 추천)
        "고객서비스 직원이 너무 불친절해요.",         # 부정 (서비스 문제)
        "빠른 배송에 만족합니다. 품질도 훌륭해요!"      # 긍정 (배송+품질)
    ]

    results = []

    for i, review in enumerate(reviews, 1):
        result = analyzer.analyze_sentiment(review)
        results.append(result)

        print(f"\n리뷰 #{i}: '{review[:25]}{'...' if len(review) > 25 else ''}'")
        print(f"   감정: {result['sentiment']} ({result['confidence']:.1%} 확신)")
        print(f"   액션: {result['action']}")
        print(f"   우선순위: {result['priority']}")

    # 통계 분석
    print("\n" + "="*60)
    print("리뷰 분석 대시보드")
    print("="*60)

    sentiments = [r['sentiment'] for r in results]
    sentiment_stats = Counter(sentiments)

    print(f"총 리뷰 수: {len(reviews)}개")
    print(f"긍정: {sentiment_stats['긍정']}개 ({sentiment_stats['긍정']/len(reviews)*100:.1f}%)")
    print(f"부정: {sentiment_stats['부정']}개 ({sentiment_stats['부정']/len(reviews)*100:.1f}%)")
    print(f"중립: {sentiment_stats['중립']}개 ({sentiment_stats['중립']/len(reviews)*100:.1f}%)")

    # 우선 처리 항목
    urgent_items = [r for r in results if "긴급" in r['priority']]
    high_items = [r for r in results if "높음" in r['priority']]

    print(f"\n긴급 처리 필요: {len(urgent_items)}건")
    print(f"우선 처리 필요: {len(high_items)}건")

    # 부서별 할당
    print(f"\n부서별 업무 할당:")
    actions = [r['action'] for r in results]
    department_actions = Counter(actions)

    for action, count in department_actions.items():
        print(f"   • {action}: {count}건")

def real_time_monitoring_demo():
    """실시간 모니터링 시뮬레이션"""
    print("\n" + "="*60)
    print("실시간 리뷰 모니터링 (5초간 시뮬레이션)")
    print("="*60)

    analyzer = BusinessSentimentAnalyzer()

    # 실시간 리뷰 스트림 시뮬레이션
    streaming_reviews = [
        "주문한 상품이 빨리 왔어요!",
        "포장이 너무 엉성해요",
        "가격 대비 만족스러운 품질",
        "교환 요청했는데 처리가 늦네요",
        "이런 제품 찾고 있었는데 딱이에요!"
    ]

    import time

    for review in streaming_reviews:
        result = analyzer.analyze_sentiment(review)

        # 실시간 알림 형태로 출력
        if "긴급" in result['priority']:
            print(f"[긴급 알림] '{review}' → {result['sentiment']} | 즉시 처리 필요!")
        elif "높음" in result['priority']:
            print(f"[우선 처리] '{review}' → {result['sentiment']} | {result['action']}")
        else:
            print(f"[일반] '{review}' → {result['sentiment']}")

        time.sleep(1)  # 1초 간격으로 시뮬레이션

# 실행
business_sentiment_demo()
real_time_monitoring_demo()

print("\n실제 활용 예시:")
print("   • 쇼핑몰: 부정 리뷰 → 고객센터 자동 연결")
print("   • 마케팅: 긍정 리뷰 → SNS 홍보 자료 활용")
print("   • 품질관리: 품질 불만 → 제조팀 즉시 알림")
print("   • 물류: 배송 불만 → 배송 프로세스 개선")
