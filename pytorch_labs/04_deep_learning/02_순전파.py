"""
학생 실습 파일
원본 노트북 셀: 47
실습 단위: 순전파

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#순전파
import torch

def forward_pass(x, W, b):
    '''
    순전파 함수:
    - x: 입력 텐서 (예: [배치 크기, 입력 차원])
    - W: 가중치 행렬 (예: [입력 차원, 출력 차원])
    - b: 바이어스 (예: [1, 출력 차원])
   '''
    # (1) 선형 변환: 가중치 곱셈과 바이어스 추가
    z = torch.mm(x, W) + b
    # (2) 활성화 함수 적용: ReLU를 사용하여 비선형성 추가
    output = torch.relu(z)
    return output

# 예시 데이터 준비
# 입력 텐서: 2개의 샘플, 각 샘플은 2차원 데이터
x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0]])

# 가중치 행렬: 2x2 행렬
W = torch.tensor([[0.5, -0.5],
                  [1.0,  1.0]])

# 바이어스: 1x2 행렬 (자동 브로드캐스팅됨)
b = torch.tensor([[1.0, 1.0]])

# 순전파 실행
output = forward_pass(x, W, b)
print(f"순전파 출력:\n {output}")
