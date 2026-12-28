"""
학생 실습 파일
원본 노트북 셀: 57
실습 단위: MNIST 데이터셋 전처리

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#MNIST 데이터셋 전처리

from torchvision import datasets, transforms

# MNIST 데이터셋 전처리: 랜덤 회전, 텐서 변환, 정규화 적용
transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
