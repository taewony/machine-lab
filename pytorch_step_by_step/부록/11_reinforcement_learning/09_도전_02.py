"""
학생 실습 파일
원본 노트북 셀: 119
실습 단위: 도전 02

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 02
class StockTradingAgent:
    def __init__(self):
        self.cash = 10000      # 초기 현금
        self.stocks = 0        # 보유 주식 수
        self.portfolio_value = []

    def get_state(self, prices, day):
        # TODO: 주가, 이동평균, RSI 등을 상태로 정의
        pass

    def choose_action(self, state):
        # TODO: 매수/매도/홀드 결정
        # 0: 홀드, 1: 매수, 2: 매도
        pass

    def calculate_reward(self, old_value, new_value):
        # TODO: 포트폴리오 가치 변화를 보상으로 계산
        pass

    def backtest(self, stock_data):
        # TODO: 과거 데이터로 전략 백테스팅
        pass

# 목표: S&P 500 수익률을 넘는 거래 전략 개발
trader_ai = StockTradingAgent()
# trader_ai.train_on_market_data()
