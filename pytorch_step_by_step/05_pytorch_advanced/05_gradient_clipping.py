"""
05_pytorch_advanced / 05_gradient_clipping.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.09 그라디언트 클리핑 적용 방식.ipynb
수정 사항 / Improvement: 원본의 불완전한 루프 스니펫을 그래디언트 폭주 + 클리핑 검증 예제로 완성.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/05_gradient_clipping.py
"""

import torch
from torch import nn, optim


def total_grad_norm(model: nn.Module) -> float:
    sq = sum((p.grad.detach() ** 2).sum().item() for p in model.parameters() if p.grad is not None)
    return sq**0.5


def main() -> None:
    torch.manual_seed(42)
    # 의도적으로 큰 입력/타깃을 만들어 큰 그래디언트 유도
    x = torch.randn(16, 4) * 50.0
    y = torch.randn(16, 1) * 50.0

    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    max_norm = 0.5
    print(f"=== Gradient Clipping Demo (max_norm={max_norm}) ===")
    for step in range(1, 6):
        pred = model(x)
        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()

        before = total_grad_norm(model)
        # 반환값은 클리핑 전 전체 norm
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        after = total_grad_norm(model)

        optimizer.step()
        print(f"Step {step} | Loss: {loss.item():10.2f} | Grad norm: {before:10.3f} -> {after:.3f}")


if __name__ == "__main__":
    main()
