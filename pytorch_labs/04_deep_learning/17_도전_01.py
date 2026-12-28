"""
학생 실습 파일
원본 노트북 셀: 68
실습 단위: 도전 01

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 01
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

def learning_rate_experiment():
    #학습률별 성능 비교 실험
    print("학습률의 마법 - 실험 시작!")
    print("=" * 50)

    # 데이터 준비
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

    # 모델 정의
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.flatten = nn.Flatten()
            self.network = nn.Sequential(
                nn.Linear(784, 128),
                nn.ReLU(),
                nn.Linear(128, 10)
            )

        def forward(self, x):
            return self.network(self.flatten(x))

    # 학습률 리스트
    learning_rates = [0.001, 0.01, 0.1, 1.0]
    colors = ['blue', 'green', 'red', 'orange']
    all_losses = {}

    plt.figure(figsize=(15, 5))

    for i, lr in enumerate(learning_rates):
        print(f"\n학습률 {lr} 실험 중...")

        # 모델과 옵티마이저 초기화
        model = SimpleNet()
        optimizer = optim.SGD(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        losses = []

        for epoch in range(20):  # 20 에포크
            epoch_loss = 0
            batch_count = 0

            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                batch_count += 1

                if batch_count >= 100:  # 처음 100 배치만
                    break

            avg_loss = epoch_loss / batch_count
            losses.append(avg_loss)

            if epoch % 5 == 0:
                print(f"  Epoch {epoch}: Loss = {avg_loss:.4f}")

        all_losses[lr] = losses

        # 그래프 그리기
        plt.subplot(1, 3, 1)
        plt.plot(losses, color=colors[i], label=f'LR={lr}', linewidth=2)
        plt.title('학습 곡선 비교')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

    # 결과 분석
    plt.subplot(1, 3, 2)
    final_losses = [all_losses[lr][-1] for lr in learning_rates]
    bars = plt.bar(range(len(learning_rates)), final_losses, color=colors)
    plt.title('최종 손실값 비교')
    plt.xlabel('학습률')
    plt.ylabel('최종 Loss')
    plt.xticks(range(len(learning_rates)), [f'{lr}' for lr in learning_rates])

    # 수치 표시
    for i, (bar, loss) in enumerate(zip(bars, final_losses)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{loss:.3f}', ha='center', va='bottom')

    # 학습률별 특성 설명
    plt.subplot(1, 3, 3)
    plt.text(0.1, 0.8, '학습률별 특성', fontsize=14, weight='bold', transform=plt.gca().transAxes)

    explanations = [
        '0.001: 안전하지만 느림',
        '0.01: 균형잡힌 선택',
        '0.1: 빠르지만 불안정',
        '1.0: 너무 큰 보폭, 발산'
    ]

    for i, exp in enumerate(explanations):
        plt.text(0.1, 0.6-i*0.15, exp, fontsize=11,
                color=colors[i], weight='bold', transform=plt.gca().transAxes)

    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # 결론
    print("\n실험 결론:")
    best_lr = learning_rates[final_losses.index(min(final_losses))]
    print(f"최적 학습률: {best_lr}")
    print(f"학습률이 너무 작으면: 학습 속도 느림")
    print(f"학습률이 너무 크면: 학습 불안정, 발산 가능")

# 실행
learning_rate_experiment()
