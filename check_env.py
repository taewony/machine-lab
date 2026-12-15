"""환경 점검: python check_env.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch

for name, mod in [("numpy", np), ("pandas", pd), ("sklearn", sklearn), ("torch", torch)]:
    print(f"{name:8s} {mod.__version__}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device  ", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

# 작은 학습 테스트: y = 3x + 2
torch.manual_seed(0)
x = torch.rand(256, 1, device=device)
y = 3 * x + 2
model = torch.nn.Linear(1, 1).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.5)
for _ in range(300):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
print(f"w={model.weight.item():.2f}, b={model.bias.item():.2f}")

# 한글 그래프 저장
for path in fm.findSystemFonts([os.environ["NANUM_FONT_DIR"]]):
    fm.fontManager.addfont(path)
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
plt.scatter(x.cpu(), y.cpu(), s=5)
plt.title("환경 점검 그래프")
plt.savefig("check_plot.png", dpi=120)
print("check_plot.png 저장 완료")
