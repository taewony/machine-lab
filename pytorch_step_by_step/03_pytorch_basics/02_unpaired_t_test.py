"""
03_pytorch_basics / 02_unpaired_t_test.py
원본 참고 / Original: 03_pytorch_basics/ex_3.09~3.10 비쌍체 t-검정.py
수정 사항 / Improvement:
- 루트 .venv에 scipy가 없어도 동작하도록 순수 NumPy/math 기반 Student's t-검정 구현.
- scipy가 설치된 경우 결과를 함께 교차 검증합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/02_unpaired_t_test.py --no-show
"""

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def student_t_test_equal_var(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """등분산 가정 독립 표본(비쌍체) t-검정. 정규 근사(대표본)로 양측 p-value 계산."""
    n1, n2 = len(a), len(b)
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    df = n1 + n2 - 2
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
    se = math.sqrt(sp2 * (1 / n1 + 1 / n2))
    t_stat = float((np.mean(a) - np.mean(b)) / se)
    # 대표본(df=998)에서 t 분포는 표준 정규 분포와 거의 동일
    p_value = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, p_value, df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window")
    args = parser.parse_args()

    rng = np.random.default_rng(1)
    man_height = rng.normal(loc=170, scale=10, size=500)
    woman_height = rng.normal(loc=150, scale=10, size=500)

    t_stat, p_value, df = student_t_test_equal_var(man_height, woman_height)
    print(f"Man   mean={man_height.mean():.2f}, std={man_height.std(ddof=1):.2f}")
    print(f"Woman mean={woman_height.mean():.2f}, std={woman_height.std(ddof=1):.2f}")
    print(f"\n[NumPy] t-statistic = {t_stat:.4f}, df = {df}, p-value ≈ {p_value:.3e}")
    print(f"Significant (p < 0.05)  : {p_value < 0.05}")
    print(f"Significant (p < 0.001) : {p_value < 0.001}")

    try:
        from scipy import stats  # type: ignore

        s_stat, s_p = stats.ttest_ind(man_height, woman_height, equal_var=True)
        print(f"[SciPy] t-statistic = {s_stat:.4f}, p-value = {s_p:.3e}")
    except ImportError:
        print("(scipy not installed; used pure NumPy/normal approximation for large df=998)")

    x = np.concatenate([man_height, woman_height])
    y = ["man"] * len(man_height) + ["woman"] * len(woman_height)
    df_plot = pd.DataFrame({"cm": x, "group": y})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = sns.displot(data=df_plot, x="cm", hue="group", kind="kde", height=4.5, aspect=1.4)
    fig.set_axis_labels("Height (cm)", "Density")
    fig.fig.suptitle("Height Distribution Comparison (Man vs Woman)", y=1.02)
    out_path = OUTPUT_DIR / "03_unpaired_t_test.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"\nSaved plot to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
