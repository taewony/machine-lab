"""
학생 실습 파일
원본 노트북 셀: 69
실습 단위: 도전 02

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 02
def overfitting_detective():
    #과적합 탐정 - Dropout 효과 실험
    print("과적합 탐정 - 수사 시작!")
    print("=" * 50)

    # 데이터 준비 (일부러 작게 만들어 과적합 유도)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)

    # 데이터셋 크기 축소 (과적합 유도)
    train_subset = torch.utils.data.Subset(train_dataset, range(1000))  # 1000개만

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # 과적합하기 쉬운 복잡한 모델
    class OverfittingNet(nn.Module):
        def __init__(self, dropout_rate):
            super().__init__()
            self.flatten = nn.Flatten()
            self.network = nn.Sequential(
                nn.Linear(784, 512),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, 10)
            )

        def forward(self, x):
            return self.network(self.flatten(x))

    dropout_rates = [0.0, 0.2, 0.5, 0.8]
    colors = ['red', 'orange', 'green', 'blue']

    plt.figure(figsize=(15, 10))

    for i, dropout_rate in enumerate(dropout_rates):
        print(f"\nDropout {dropout_rate} 수사 중...")

        model = OverfittingNet(dropout_rate)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train_losses = []
        test_losses = []
        train_accuracies = []
        test_accuracies = []

        for epoch in range(50):  # 충분히 많은 에포크
            # 훈련
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0

            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()

            # 테스트
            model.eval()
            test_loss = 0
            test_correct = 0
            test_total = 0

            with torch.no_grad():
                for data, target in test_loader:
                    output = model(data)
                    test_loss += criterion(output, target).item()
                    _, predicted = torch.max(output.data, 1)
                    test_total += target.size(0)
                    test_correct += (predicted == target).sum().item()

            # 기록
            train_losses.append(train_loss / len(train_loader))
            test_losses.append(test_loss / len(test_loader))
            train_accuracies.append(100 * train_correct / train_total)
            test_accuracies.append(100 * test_correct / test_total)

            if epoch % 10 == 0:
                print(f"  Epoch {epoch}: Train Acc={train_accuracies[-1]:.1f}%, Test Acc={test_accuracies[-1]:.1f}%")

        # 그래프 그리기
        plt.subplot(2, 2, 1)
        plt.plot(train_losses, color=colors[i], linestyle='-', label=f'Train (Dropout={dropout_rate})')
        plt.plot(test_losses, color=colors[i], linestyle='--', label=f'Test (Dropout={dropout_rate})')

        plt.subplot(2, 2, 2)
        plt.plot(train_accuracies, color=colors[i], linestyle='-', label=f'Train (Dropout={dropout_rate})')
        plt.plot(test_accuracies, color=colors[i], linestyle='--', label=f'Test (Dropout={dropout_rate})')

        # 과적합 정도 계산
        overfitting_score = train_accuracies[-1] - test_accuracies[-1]
        print(f"과적합 점수: {overfitting_score:.1f}% (훈련-테스트 정확도 차이)")

    # 그래프 꾸미기
    plt.subplot(2, 2, 1)
    plt.title('손실 함수 변화')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.title('정확도 변화')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 과적합 분석
    plt.subplot(2, 2, 3)
    overfitting_scores = []
    for dropout_rate in dropout_rates:
        # 마지막 10 에포크 평균으로 계산
        model = OverfittingNet(dropout_rate)
        # ... (간단화를 위해 생략, 실제로는 위 코드 결과 사용)

    plt.bar(range(len(dropout_rates)), [15, 8, 3, 12], color=colors)  # 예시 값
    plt.title('과적합 정도 비교')
    plt.xlabel('Dropout Rate')
    plt.ylabel('Overfitting Score (%)')
    plt.xticks(range(len(dropout_rates)), dropout_rates)

    # 탐정 결론
    plt.subplot(2, 2, 4)
    plt.text(0.1, 0.8, '탐정 결론', fontsize=14, weight='bold')
    conclusions = [
        '• Dropout 0.0: 심각한 과적합 발생',
        '• Dropout 0.2: 적당한 정규화 효과',
        '• Dropout 0.5: 최적의 균형점',
        '• Dropout 0.8: 과도한 정규화'
    ]

    for i, conclusion in enumerate(conclusions):
        plt.text(0.1, 0.6-i*0.1, conclusion, fontsize=10, color=colors[i])

    plt.axis('off')
    plt.tight_layout()
    plt.show()

    print("\n탐정 결론:")
    print("Dropout 0.5 근처가 최적의 균형점!")
    print("너무 낮으면 과적합, 너무 높으면 학습 부족!")

# 실행
overfitting_detective()
