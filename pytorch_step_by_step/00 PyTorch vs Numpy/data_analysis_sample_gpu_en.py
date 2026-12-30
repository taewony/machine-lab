# =========================================================
# Binary classification pipeline (CPU / GPU)
# Data -> Model -> Train -> Evaluate -> Visualize
# Goal: learn the boundary x1 + x2 = 0 from 200 labeled 2D points
# =========================================================
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# --- Device: use the GPU if one is available, otherwise the CPU ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_gpu = device.type == "cuda"
print(f"Device: {device}")
if use_gpu:
    print(f"GPU name: {torch.cuda.get_device_name(0)}")


# ---------------------------------------------------------
# 3-1  Dataset and DataLoader
# ---------------------------------------------------------
class SimpleDataset(Dataset):
    """Random 2D points; label is 1 when x1 + x2 > 0."""

    def __init__(self, n_samples=200, seed=0):
        torch.manual_seed(seed)
        self.X = torch.randn(n_samples, 2)                  # inputs (N, 2)
        self.y = (self.X.sum(dim=1) > 0).float()            # labels (N,), float for the loss

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


dataset = SimpleDataset()                                   # data stays in CPU memory
loader = DataLoader(dataset, batch_size=16, shuffle=True,
                    pin_memory=use_gpu)                     # faster CPU -> GPU copies


# ---------------------------------------------------------
# 3-2  Model, loss function, optimizer
# ---------------------------------------------------------
torch.manual_seed(42)                                       # reproducible init and shuffling

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),                                        # outputs a logit, not a probability
).to(device)                                                # move parameters to the device

criterion = nn.BCEWithLogitsLoss()                          # sigmoid + BCE, numerically stable
optimizer = optim.SGD(model.parameters(), lr=0.1)


# ---------------------------------------------------------
# 3-3  Training loop with per-epoch metrics
# ---------------------------------------------------------
# The full dataset is small, so copy it to the device once for evaluation
X_all = dataset.X.to(device)
y_all = dataset.y.to(device)


@torch.no_grad()
def predict_proba(model, X):
    """Return P(y=1) for each row of X."""
    model.eval()
    return torch.sigmoid(model(X)).squeeze(1)


def accuracy_of(probs, y):
    """Fraction of predictions that match the labels (threshold 0.5)."""
    return ((probs > 0.5) == y.bool()).float().mean().item()


num_epochs = 10
history = {"loss": [], "acc": []}
best_loss, best_state = float("inf"), None

for epoch in range(num_epochs):
    model.train()
    running_loss = torch.zeros((), device=device)           # accumulate on the device

    for X_batch, y_batch in loader:
        # Inputs and labels must be on the same device as the model
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()                               # 1) reset gradients
        logits = model(X_batch).squeeze(1)                  # 2) forward pass
        loss = criterion(logits, y_batch)                   # 3) compute loss
        loss.backward()                                     # 4) backpropagation
        optimizer.step()                                    # 5) update parameters

        running_loss += loss.detach() * len(X_batch)        # no .item(): avoids a sync per batch

    avg_loss = running_loss.item() / len(dataset)           # per-sample average
    train_acc = accuracy_of(predict_proba(model, X_all), y_all)
    history["loss"].append(avg_loss)
    history["acc"].append(train_acc)

    # Keep a copy of the parameters with the lowest training loss
    if avg_loss < best_loss:
        best_loss, best_state = avg_loss, copy.deepcopy(model.state_dict())

    print(f"Epoch {epoch + 1:2d}: Loss = {avg_loss:.4f}, Acc = {train_acc:.4f}")

model.load_state_dict(best_state)


# ---------------------------------------------------------
# 3-4  Evaluate the trained model
# ---------------------------------------------------------
probs = predict_proba(model, X_all)
accuracy = accuracy_of(probs, y_all)
print(f"\nFinal training accuracy: {accuracy:.4f}")


# ---------------------------------------------------------
# 3-5  Visualize (NumPy and Matplotlib work on CPU memory only)
# ---------------------------------------------------------
X_np, y_np = dataset.X.numpy(), dataset.y.numpy()
probs_np = probs.cpu().numpy()
epochs = range(1, num_epochs + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Training Summary", fontsize=16, fontweight="bold")

# (1) Loss and (2) accuracy curves
for ax, key, title, color in [(axes[0, 0], "loss", "Average Loss per Epoch", "crimson"),
                              (axes[0, 1], "acc", "Training Accuracy per Epoch", "steelblue")]:
    ax.plot(epochs, history[key], marker="o", color=color, linewidth=2)
    ax.set(title=title, xlabel="Epoch", ylabel=key)
    ax.grid(True, alpha=0.3)
axes[0, 1].set_ylim(0, 1.05)

# (3) Decision boundary: predict on a 300 x 300 grid
ax = axes[1, 0]
lo, hi = X_np.min(axis=0) - 0.5, X_np.max(axis=0) + 0.5
xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32, device=device)
zz = predict_proba(model, grid).cpu().numpy().reshape(xx.shape)

contour = ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.7)
ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=2)
ax.scatter(X_np[:, 0], X_np[:, 1], c=y_np, cmap="RdBu_r", edgecolors="k", s=40)
ax.set(title=f"Decision Boundary (Accuracy = {accuracy:.3f})", xlabel="x1", ylabel="x2")
fig.colorbar(contour, ax=ax, label="P(y=1)")

# (4) Predicted probability distribution per class
ax = axes[1, 1]
for label, color in [(0, "blue"), (1, "red")]:
    ax.hist(probs_np[y_np == label], bins=20, alpha=0.6, color=color,
            edgecolor="k", label=f"True class {label}")
ax.axvline(0.5, color="black", linestyle="--", linewidth=2, label="Threshold 0.5")
ax.set(title="Predicted Probabilities", xlabel="P(y=1)", ylabel="Number of samples")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_results.png", dpi=120, bbox_inches="tight")
plt.show()
