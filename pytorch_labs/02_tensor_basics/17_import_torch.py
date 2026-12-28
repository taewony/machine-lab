"""
학생 실습 파일
원본 노트북 셀: 35
실습 단위: import torch

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

if torch.cuda.is_available():
    print("GPU 사용 가능!")
else:
    print("GPU를 사용할 수 없습니다. CPU 모드로 실행합니다.")
