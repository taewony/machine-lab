"""
학생 실습 파일
원본 노트북 셀: 70
실습 단위: 도전 03

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 03
def build_super_cnn():
    #98% 정확도를 목표로 하는 고성능 CNN
    print("98% 정확도 CNN 건설 프로젝트!")
    print("=" * 50)

    # 고급 데이터 증강
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # 고성능 CNN 아키텍처
    class SuperCNN(nn.Module):
        def __init__(self):
            super(SuperCNN, self).__init__()

            # Convolutional Block 1
            self.conv1 = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(0.25)
            )

            # Convolutional Block 2
            self.conv2 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(0.25)
            )

            # Convolutional Block 3
            self.conv3 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Dropout2d(0.25)
            )

            # Fully Connected Layers
            self.fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 7 * 7, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 10)
            )

        def forward(self, x):
            x = self.conv1(x)     # 28x28 -> 14x14
            x = self.conv2(x)     # 14x14 -> 7x7
            x = self.conv3(x)     # 7x7 (채널만 증가)
            x = self.fc(x)
            return x

    # 모델, 손실함수, 옵티마이저 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SuperCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)

    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    print(f"사용 장치: {device}")

    # 훈련
    best_accuracy = 0
    train_losses = []
    test_accuracies = []

    for epoch in range(25):
        # 훈련 모드
        model.train()
        running_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/25, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}')

        # 검증
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = 100 * correct / total
        train_losses.append(running_loss / len(train_loader))
        test_accuracies.append(accuracy)

        print(f'Epoch {epoch+1} 완료: 정확도 {accuracy:.3f}%')

        # 최고 성능 기록
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), 'best_cnn_model.pth')
            print(f'새로운 최고 기록: {best_accuracy:.3f}%!')

        scheduler.step()

    # 결과 시각화
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(train_losses, 'b-', label='Training Loss')
    plt.title('훈련 손실')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(test_accuracies, 'g-', linewidth=2, label='Test Accuracy')
    plt.axhline(y=98, color='r', linestyle='--', label='목표 (98%)')
    plt.title('테스트 정확도')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    # 혼동 행렬
    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(target.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    plt.subplot(1, 3, 3)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('혼동 행렬')
    plt.ylabel('실제')
    plt.xlabel('예측')

    plt.tight_layout()
    plt.show()

    # 최종 결과
    print(f"\n최종 결과:")
    print(f"최고 정확도: {best_accuracy:.3f}%")

    if best_accuracy >= 98.0:
        print("축하합니다! 98% 목표 달성!")
        print("당신은 이제 CNN 마스터입니다!")
    else:
        print(f"목표까지 {98.0 - best_accuracy:.3f}% 남았습니다.")
        print("힌트: 더 많은 에포크, 데이터 증강, 앙상블 시도해보세요!")

    return model, best_accuracy

# 실행
super_model, final_accuracy = build_super_cnn()
