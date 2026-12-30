"""
01_intro / 05_matplotlib_korean_font.py
원본 참고 / Original: 01_pytorch_intro/12_windows_나눔_폰트_설치.py,
                     12_linux_나눔_폰트_설치.py, 13_plt_figure.py

수정 사항 / Fix:
- OS(Windows/macOS/Linux)별로 한글 폰트를 자동 탐색하고, 없을 경우 영문 라벨로 안전하게 폴백합니다.
- 원본 13_plt_figure.py의 `import matplotlib.pyplot as plt` 누락 버그 수정.
- 결과를 outputs/01_font_test.png 로 저장합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/05_matplotlib_korean_font.py
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/05_matplotlib_korean_font.py --no-show
"""

import argparse
from pathlib import Path
import platform

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def setup_korean_font() -> str | None:
    """사용 가능한 한글 폰트를 matplotlib에 설정하고 폰트 이름을 반환한다."""
    preferred = [
        "NanumGothic",
        "NanumBarunGothic",
        "Malgun Gothic",  # Windows 기본 한글 폰트
        "AppleGothic",    # macOS 기본 한글 폰트
        "Noto Sans CJK KR",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}

    for name in preferred:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            print(f"[Font] Using system font: {name}")
            return name

    # Linux 등에서 직접 경로 탐색
    candidate_paths = []
    if platform.system() == "Windows":
        candidate_paths = [
            Path("C:/Windows/Fonts/NanumGothic.ttf"),
            Path("C:/Windows/Fonts/malgun.ttf"),
        ]
    elif platform.system() == "Linux":
        candidate_paths = [
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/nanum/NanumGothic.ttf"),
        ]

    for p in candidate_paths:
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            name = font_manager.FontProperties(fname=str(p)).get_name()
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            print(f"[Font] Loaded font file: {p} ({name})")
            return name

    matplotlib.rcParams["axes.unicode_minus"] = False
    print("[Font] Korean font not found. Falling back to English labels.")
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    font_name = setup_korean_font()

    x = np.arange(1, 11)
    y = np.exp(-x * 0.3)

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, y, marker="o", label="실험 결과" if font_name else "Experiment")
    if font_name:
        plt.title(f"PyTorch 학습 손실 곡선 테스트 ({font_name})")
        plt.xlabel("학습 반복 횟수 (Epoch)")
        plt.ylabel("손실 값 (Loss)")
    else:
        plt.title("PyTorch Training Loss Curve Test")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = OUTPUT_DIR / "01_font_test.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
