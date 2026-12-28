"""
학생 실습 파일
원본 노트북 셀: 106
실습 단위: 도전 01

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 01
import matplotlib.pyplot as plt
from collections import deque
import time

class RealTimeSentimentMonitor:
    def __init__(self):
        self.sentiment_history = deque(maxlen=100)

    def analyze_stream(self, comment_stream):
        #댓글 스트림을 실시간 분석
        for comment in comment_stream:
            sentiment = self.predict_sentiment(comment)
            self.sentiment_history.append(sentiment)
            self.update_dashboard()
            time.sleep(0.1)  # 실시간 시뮬레이션

    def update_dashboard(self):
        #실시간 대시보드 업데이트
        # TODO: 감정 비율 차트, 트렌드 그래프 등
        pass

# 실제 SNS 데이터로 테스트
monitor = RealTimeSentimentMonitor()
