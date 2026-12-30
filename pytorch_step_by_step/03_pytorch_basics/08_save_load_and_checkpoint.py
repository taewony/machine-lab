"""
03_pytorch_basics / 08_save_load_and_checkpoint.py
원본 참고 / Original: 03_pytorch_basics/ex_3.47 ~ ex_3.52
수정 사항 / Fix:
- PyTorch 2.6+ 의 `torch.load(..., weights_only=True)` 기본값 호환.
- 가장 권장되는 `state_dict()` 저장/로드 패턴과 체크포인트 학습 재개(resume) 패턴을 한 파일에서 검증.
- 원본 ex_3.52의 매 배치 출력 버그와 map_location 누락 수정.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/08_save_load_and_checkpoint.py
"""

from pathlib import Path

import torch
from torch import nn, optim

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


class QuadraticNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    raw_x = torch.linspace(-5, 5, 100)
    features = torch.stack([raw_x**2, raw_x], dim=1)
    targets = (2.5 * raw_x**2 - 1.0 * raw_x + 3.0).unsqueeze(1)
    return features, targets


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = make_data()
    x, y = x.to(device), y.to(device)

    model = QuadraticNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    # 1) 1단계 학습 (Epoch 1~100) 후 체크포인트 저장
    print("=== Stage 1: Train epochs 1..100 & save state_dict + checkpoint ===")
    for epoch in range(1, 101):
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"Loss at epoch 100: {loss.item():.4f}")

    state_path = OUT_DIR / "quadratic_state_dict.pt"
    ckpt_path = OUT_DIR / "quadratic_checkpoint.pt"

    torch.save(model.state_dict(), state_path)
    torch.save(
        {
            "model": "QuadraticNet",
            "epoch": 100,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss.item(),
            "description": "QuadraticNet checkpoint at epoch 100",
        },
        ckpt_path,
    )
    print(f"Saved: {state_path.name}, {ckpt_path.name}")

    # 2) state_dict 로드 (weights_only=True — 권장, 안전)
    print("\n=== Stage 2: Load state_dict (weights_only=True) ===")
    eval_model = QuadraticNet().to(device)
    eval_model.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
    eval_model.eval()
    with torch.no_grad():
        sample = torch.tensor([[1.0, 1.0], [25.0, 5.0]], device=device)
        print(f"Predictions for x=1, 5: {eval_model(sample).squeeze().tolist()}")

    # 3) 체크포인트에서 학습 재개 (Epoch 101~300)
    print("\n=== Stage 3: Resume from checkpoint (epochs 101..300) ===")
    resumed_model = QuadraticNet().to(device)
    resumed_opt = optim.Adam(resumed_model.parameters(), lr=0.05)

    # 텐서 외 문자열(description) 등 메타데이터가 포함된 경우 weights_only=False 사용
    # 주의: 신뢰할 수 있는 파일에만 weights_only=False 사용!
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    resumed_model.load_state_dict(ckpt["model_state_dict"])
    resumed_opt.load_state_dict(ckpt["optimizer_state_dict"])
    start_epoch = ckpt["epoch"] + 1
    print(f"Loaded: {ckpt['description']} (prev loss={ckpt['loss']:.4f})")

    for epoch in range(start_epoch, 301):
        loss = criterion(resumed_model(x), y)
        resumed_opt.zero_grad()
        loss.backward()
        resumed_opt.step()
        if epoch % 100 == 0:
            print(f"  Epoch {epoch:3d} | Loss: {loss.item():.4f}")

    w = resumed_model.layer.weight.detach().cpu().numpy().ravel()
    b = resumed_model.layer.bias.detach().cpu().item()
    print(f"Learned: y ≈ {w[0]:.2f}*x² + {w[1]:.2f}*x + {b:.2f}  (true: 2.50, -1.00, 3.00)")


if __name__ == "__main__":
    main()
