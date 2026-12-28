import numpy as np

DATA_FILE = "train_data.npz"
rng = np.random.default_rng(42)   # 시드 고정: 실행할 때마다 같은 결과

# =========================================================
# 1. 학습 데이터를 미리 생성해 파일로 저장 (정답 규칙: y = 2x + 1 + 노이즈)
# =========================================================
num_samples = 1000
x_data = rng.uniform(0, 5, size=num_samples)
noise = rng.normal(0, 0.5, size=num_samples)   # 실제 데이터처럼 약간의 오차 추가
y_data = 2 * x_data + 1 + noise

np.savez(DATA_FILE, x=x_data, y=y_data)
print(f"저장 완료: {DATA_FILE} ({num_samples}개)")

# =========================================================
# 2. 저장한 numpy array 불러오기
# =========================================================
with np.load(DATA_FILE) as data:
    x, y = data["x"], data["y"]

# =========================================================
# 3. 파라미터와 하이퍼파라미터 설정
# =========================================================
w = 0.0
b = 0.0

learning_rate = 0.02
epochs = 50        # 전체 데이터를 몇 번 반복해서 볼 것인가
batch_size = 32    # 한 번의 업데이트에 사용할 샘플 수

# 1 epoch당 업데이트 횟수 (마지막 batch는 32개보다 작을 수 있음)
steps_per_epoch = int(np.ceil(len(x) / batch_size))
print(f"batch_size={batch_size}, epoch당 {steps_per_epoch} step\n")

# =========================================================
# 4. Mini-batch 경사하강법으로 학습
# =========================================================
for epoch in range(1, epochs + 1):
    # epoch마다 순서를 섞는다 (x와 y에 같은 index를 사용)
    indices = rng.permutation(len(x))

    for start in range(0, len(x), batch_size):
        batch_idx = indices[start:start + batch_size]
        x_batch, y_batch = x[batch_idx], y[batch_idx]

        # 순전파: 예측과 오차
        error = (w * x_batch + b) - y_batch

        # batch의 MSE를 w, b로 편미분
        dw = 2 * np.mean(error * x_batch)
        db = 2 * np.mean(error)

        # batch마다 파라미터 업데이트
        w -= learning_rate * dw
        b -= learning_rate * db

    # epoch가 끝나면 전체 데이터로 MSE 확인
    if epoch == 1 or epoch % 10 == 0:
        mse = np.mean((w * x + b - y) ** 2)
        print(f"Epoch {epoch:3d} | MSE: {mse:.6f} | w: {w:.4f}, b: {b:.4f}")

print(f"\n최종 학습 결과 -> y = {w:.2f}x + {b:.2f}")
