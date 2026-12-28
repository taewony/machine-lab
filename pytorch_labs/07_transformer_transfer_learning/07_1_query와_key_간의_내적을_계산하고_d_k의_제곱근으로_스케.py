"""
학생 실습 파일
원본 노트북 셀: 78
실습 단위: 1. Query와 Key 간의 내적을 계산하고, d_k의 제곱근으로 스케일링

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def simple_self_attention(x):
    '''
    간단한 Self-Attention 모듈
    입력:
      x: [batch_size, seq_length, d_model] 형태의 텐서
    출력:
      output: Attention이 적용된 최종 출력
      attention: 각 단어(토큰) 간의 Attention 가중치 행렬
    '''
    d_k = x.size(-1)  # 모델 차원
    Q = x  # Query (단순화를 위해 동일한 x 사용)
    K = x  # Key
    V = x  # Value

    # 1. Query와 Key 간의 내적을 계산하고, d_k의 제곱근으로 스케일링
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    # 2. Softmax를 통해 각 단어 간의 Attention 가중치 계산
    attention = F.softmax(scores, dim=-1)
    # 3. 가중치를 Value에 곱하여 최종 출력 계산
    output = torch.matmul(attention, V)
    return output, attention

# 예시 입력: 배치 크기 1, 시퀀스 길이 5, 모델 차원 4
x_example = torch.randn(1, 5, 4)
output, attention = simple_self_attention(x_example)

print(f"Self-Attention 출력:\n {output}")
print(f"Attention 가중치:\n {attention}")

# Attention 가중치 시각화 (첫 번째 배치에 대한 시각화)
plt.figure(figsize=(6, 5))
plt.imshow(attention[0].detach().numpy(), cmap='viridis')
plt.title('Self-Attention 가중치')
plt.xlabel('Key 인덱스')
plt.ylabel('Query 인덱스')
plt.colorbar()
plt.show()
