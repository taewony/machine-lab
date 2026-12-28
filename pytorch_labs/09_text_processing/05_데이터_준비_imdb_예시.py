"""
학생 실습 파일
원본 노트북 셀: 91
실습 단위: 데이터 준비 (IMDb 예시)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#데이터 준비 (IMDb 예시)
import torch
from torch.nn.utils.rnn import pad_sequence

# 예시: 미리 전처리된 데이터 (리스트 형태의 단어 인덱스 시퀀스)
# 실제로는 torchtext 또는 직접 전처리 과정을 거쳐야 합니다.
x_train_seq = [torch.tensor([1, 5, 23, 67, 89, 34]), torch.tensor([45, 78, 12, 34]),
               torch.tensor([1, 5, 23, 67]), torch.tensor([45, 78, 12, 34, 90])]
y_train = torch.tensor([1, 0, 1, 0])

# 패딩: 시퀀스 길이를 동일하게 맞춥니다.
x_train = pad_sequence(x_train_seq, batch_first=True, padding_value=0)
print(f"패딩된 입력 데이터 shape: {x_train.shape}")  # 예: [4, 최대 시퀀스 길이]
