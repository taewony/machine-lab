"""
학생 실습 파일
원본 노트북 셀: 64
실습 단위: (1) 손실 곡선

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# (1) 손실 곡선
plt.figure(figsize=(6,4))
plt.plot(train_losses, 'b-', label='Training Loss')
plt.title('Training Loss Over Time')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# (2) 틀린 예측(재출력)
plt.figure(figsize=(10,4))
for i in range(len(wrong_images)):
    ax = plt.subplot(1,6,i+1)
    ax.imshow(wrong_images[i].squeeze(), cmap='gray')
    ax.axis('off')
    ax.set_title(f'실제:{wrong_targets[i]}\n예측:{wrong_preds[i]}', fontsize=10)
plt.suptitle("틀린 예측 사례", fontsize=14)
plt.tight_layout()
plt.show()

# (3) 혼동 행렬
# 전체 예측값/실제값 수집
all_preds, all_labels = [], []
model.eval()
with torch.no_grad():
    for data, target in test_loader:
        out = model(data)
        all_preds.extend(out.argmax(dim=1).tolist())
        all_labels.extend(target.tolist())

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
