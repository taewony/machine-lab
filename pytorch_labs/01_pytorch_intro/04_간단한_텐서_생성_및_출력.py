"""
학생 실습 파일
원본 노트북 셀: 4
실습 단위: 간단한 텐서 생성 및 출력

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

def main():
    # 간단한 텐서 생성 및 출력
    x = torch.tensor([1.0, 2.0, 3.0])
    print('Hello, PyTorch!')
    print(f'Tensor x: {x}')

main()
