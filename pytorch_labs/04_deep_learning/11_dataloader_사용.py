"""
학생 실습 파일
원본 노트북 셀: 58
실습 단위: DataLoader 사용

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#DataLoader 사용
from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
data_iter = iter(train_loader)
images, labels = next(data_iter)
print(f"배치 이미지의 shape: {images.shape}")  # 예상: torch.Size([64, 1, 28, 28])
