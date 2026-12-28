"""
학생 실습 파일
원본 노트북 셀: 36
실습 단위: GPU 사용 가능 여부에 따라 'cuda' 또는 'cpu' 선택

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

# GPU 사용 가능 여부에 따라 'cuda' 또는 'cpu' 선택
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용할 디바이스: {device}")

# 텐서 생성 후 지정한 디바이스로 이동
x = torch.tensor([1.0, 2.0, 3.0]).to(device)
print(f"x가 위치한 디바이스: {x.device}")
