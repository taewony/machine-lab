"""
학생 실습 파일
원본 노트북 셀: 60
실습 단위: 하이퍼파라미터 튜닝 (학습률 변화에 따른 손실 시각화)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#하이퍼파라미터 튜닝 (학습률 변화에 따른 손실 시각화)
import matplotlib.pyplot as plt
import torch.optim as optim

learning_rates = [0.1, 0.01, 0.001, 0.0001]
final_losses = []

for lr in learning_rates:
    model = SimpleMLP()  # 모델 초기화(SimpleMLP는 이전에 정의된 분류 신경망 모델)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 10 에폭 동안 학습 (실제 실험에서는 더 많은 에폭 사용 가능)
    for epoch in range(10):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    # 테스트 데이터셋을 이용하여 모델 평가 (평균 손실을 기록)
    loss_avg = evaluate(model, test_loader)
    final_losses.append(loss_avg)

plt.plot(learning_rates, final_losses, marker='o')
plt.xlabel("Learning Rate")  #학습률
plt.ylabel("Final Loss")  #최종 손실
plt.title("Learning Rate vs. Final Loss")  #학습률에 따른 최종 손실 변화
plt.xscale('log')
plt.show()
