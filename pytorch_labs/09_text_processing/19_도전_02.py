"""
학생 실습 파일
원본 노트북 셀: 107
실습 단위: 도전 02

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 02
class MultilingualSentimentAnalyzer:
    def __init__(self):
        self.models = {
            'ko': None,  # 한국어 모델
            'en': None,  # 영어 모델
            'ja': None   # 일본어 모델
        }

    def detect_language(self, text):
        # TODO: 언어 자동 감지
        pass

    def analyze_multilingual(self, texts):
        results = []
        for text in texts:
            lang = self.detect_language(text)
            sentiment = self.models[lang].predict(text)
            results.append({
                'text': text,
                'language': lang,
                'sentiment': sentiment
            })
        return results

# 테스트 데이터
multilingual_reviews = [
    "이 영화 정말 재미있어요!",           # 한국어
    "This movie is absolutely amazing!",  # 영어
    "この映画は本当に面白いです！"          # 일본어
]
