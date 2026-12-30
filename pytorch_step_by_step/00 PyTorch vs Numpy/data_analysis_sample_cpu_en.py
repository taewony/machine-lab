# =========================================================
# [Pipeline] Build dataset → Define model → Train → Evaluate → Visualize
# =========================================================
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import numpy as np

# --- Korean font setup (for Windows / macOS / Linux) ---
import platform
if platform.system() == 'Windows':
    plt.rcParams['font.family'] = 'Malgun Gothic'
else: # Linux etc.: assumes NanumGothic or a similar font is installed
    plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False   # Prevent broken minus signs

# =========================================================
# [Program 3-1] Build the Dataset and DataLoader
# =========================================================
class SimpleDataset(Dataset):
    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.X = torch.randn(200, 2)                        # Inputs (200 × 2)
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).long()   # Binary labels

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = SimpleDataset()
loader = DataLoader(dataset, batch_size=16, shuffle=True)


# =========================================================
# [Program 3-2] Define the model, loss function, and optimizer
# =========================================================
torch.manual_seed(42)   # Make model initialization reproducible

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
)

criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)


# =========================================================
# [Program 3-3] Training loop + per-epoch metric logging
# =========================================================
num_epochs = 10

# --- Records used for visualization ---
history = {
    'loss': [],        # Average loss per epoch
    'acc': [],         # Training accuracy per epoch
}
best_state = None      # Holds the parameters with the lowest loss
best_loss = float('inf')

def evaluate_accuracy(model, X, y):
    """Helper that computes accuracy on the given data."""
    model.eval()
    with torch.no_grad():
        preds = (model(X).squeeze(1) > 0.5).long()
        acc = (preds == y).float().mean().item()
    model.train()
    return acc

for epoch in range(num_epochs):
    model.train()               # Training mode (not in the original; added to be explicit)
    epoch_loss = 0.0

    for X_batch, y_batch in loader:
        optimizer.zero_grad()                              # 1) Reset gradients
        outputs = model(X_batch).squeeze(1)                # 2) Forward pass
        loss = criterion(outputs, y_batch.float())         # 3) Compute loss
        loss.backward()                                    # 4) Compute gradients (backpropagation)
        optimizer.step()                                   # 5) Update parameters

        epoch_loss += loss.item()

    # --- Aggregate per-epoch metrics ---
    avg_loss = epoch_loss / len(loader)                    # Mean of the batch means
    train_acc = evaluate_accuracy(model, dataset.X, dataset.y)

    history['loss'].append(avg_loss)
    history['acc'].append(train_acc)

    # Save the best parameters (basis of early stopping)
    if avg_loss < best_loss:
        best_loss = avg_loss
        best_state = copy.deepcopy(model.state_dict())

    print(f"Epoch {epoch+1:2d}: Loss = {avg_loss:.4f}, Acc = {train_acc:.4f}")

# Restore the parameters with the lowest loss
model.load_state_dict(best_state)


# =========================================================
# [Program 3-4] Evaluate the trained model
# =========================================================
with torch.no_grad():
    X_all = dataset.X
    y_all = dataset.y
    probs = model(X_all).squeeze(1)                 # Probabilities (N,)
    preds = (probs > 0.5).long()
    accuracy = (preds == y_all).float().mean().item()

print(f"\nFinal Training accuracy: {accuracy:.4f}")


# =========================================================
# [Program 3-5] Visualize the training results
# =========================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('학습 결과 요약', fontsize=16, fontweight='bold')

# --- (1) Loss curve per epoch ---
ax = axes[0, 0]
ax.plot(range(1, num_epochs + 1), history['loss'],
        marker='o', color='crimson', linewidth=2)
ax.set_title('에포크별 평균 손실 (Loss)')
ax.set_xlabel('Epoch')
ax.set_ylabel('BCE Loss')
ax.grid(True, alpha=0.3)

# --- (2) Accuracy curve per epoch ---
ax = axes[0, 1]
ax.plot(range(1, num_epochs + 1), history['acc'],
        marker='s', color='steelblue', linewidth=2)
ax.set_title('에포크별 훈련 정확도 (Accuracy)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

# --- (3) Decision Boundary ---
# Predict probabilities over the whole 2D input space and draw them as contours
ax = axes[1, 0]
xx, yy = np.meshgrid(
    np.linspace(dataset.X[:, 0].min() - 0.5, dataset.X[:, 0].max() + 0.5, 300),
    np.linspace(dataset.X[:, 1].min() - 0.5, dataset.X[:, 1].max() + 0.5, 300)
)
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
with torch.no_grad():
    zz = model(grid).squeeze(1).numpy().reshape(xx.shape)

contour = ax.contourf(xx, yy, zz, levels=20, cmap='RdBu_r', alpha=0.7)
ax.contour(xx, yy, zz, levels=[0.5], colors='black', linewidths=2)  # Decision boundary line

scatter = ax.scatter(dataset.X[:, 0].numpy(), dataset.X[:, 1].numpy(),
                     c=dataset.y.numpy(), cmap='RdBu_r',
                     edgecolors='k', s=40)
ax.set_title(f'결정 경계 (Accuracy = {accuracy:.3f})')
ax.set_xlabel('x₁')
ax.set_ylabel('x₂')
plt.colorbar(contour, ax=ax, label='P(y=1)')

# --- (4) Predicted probability distribution (histogram per class) ---
ax = axes[1, 1]
probs_np = probs.numpy()
y_np = y_all.numpy()
ax.hist(probs_np[y_np == 0], bins=20, alpha=0.6, label='실제 클래스 0',
        color='blue', edgecolor='k')
ax.hist(probs_np[y_np == 1], bins=20, alpha=0.6, label='실제 클래스 1',
        color='red', edgecolor='k')
ax.axvline(0.5, color='black', linestyle='--', linewidth=2, label='임계값 0.5')
ax.set_title('예측 확률 분포')
ax.set_xlabel('P(y=1)')
ax.set_ylabel('샘플 수')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_results.png', dpi=120, bbox_inches='tight')
plt.show()