"""
학생 실습 파일
원본 노트북 셀: 93
실습 단위: 모델 학습 및 평가

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#모델 학습 및 평가
# 학습 루프 (에포크 5회 예시)
num_epochs = 5
for epoch in range(num_epochs):
    model_lstm.train()
    total_loss = 0.0
    for batch_x, batch_y in [(x_train, y_train)]:  # 실제로는 DataLoader를 사용합니다.
        optimizer.zero_grad()
        outputs = model_lstm(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / 1  # DataLoader 사용 시 배치 수로 나눕니다.
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

# 평가: 간단히 학습 데이터로 평가 (실제 실습에서는 별도의 테스트셋 사용)
model_lstm.eval()
with torch.no_grad():
    outputs = model_lstm(x_train)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == y_train).sum().item()
    accuracy = 100 * correct / y_train.size(0)
print(f"모델 정확도: {accuracy:.2f}%")
