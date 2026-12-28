"""
학생 실습 파일
원본 노트북 셀: 46
실습 단위: 피자 가격 예측 모델 (y = 2x + 3)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 피자 가격 예측 모델 (y = 2x + 3)
def pizza_price_model(size):
    #피자 크기 → 가격 예측
    weight = 2  # 크기당 2천원
    bias = 3    # 기본 요금 3천원
    price = weight * size + bias  # 선형 계산
    return price

# 실제 사용
size = 5  # 5인치 피자
predicted_price = pizza_price_model(size)
print(f"{size}인치 피자 예상 가격: {predicted_price}천원")
