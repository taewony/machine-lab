"""
학생 실습 파일
원본 노트북 셀: 25
실습 단위: 마스크텐서

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#마스크텐서
import torch

# 예시 텐서 생성
data = torch.tensor([[10, 20, 30],
                     [40, 50, 60],
                     [70, 80, 90]])

# 조건: 값이 50보다 큰 경우 True, 그렇지 않으면 False
mask = data > 50
print(f'마스크 텐서:\n {mask}')
