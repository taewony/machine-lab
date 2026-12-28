"""
학생 실습 파일
원본 노트북 셀: 77
실습 단위: 간단한 다이어그램 예시 (Matplotlib을 이용한 시각화)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#간단한 다이어그램 예시 (Matplotlib을 이용한 시각화)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)

# 인코더 블록
encoder = Rectangle((0.5, 3.5), 3, 2, edgecolor='blue', facecolor='none', lw=2)
ax.add_patch(encoder)
ax.text(2, 5.8, '인코더', horizontalalignment='center', fontsize=12)

# 디코더 블록
decoder = Rectangle((6.5, 3.5), 3, 2, edgecolor='green', facecolor='none', lw=2)
ax.add_patch(decoder)
ax.text(8, 5.8, '디코더', horizontalalignment='center', fontsize=12)

# Self-Attention (인코더 내부)
encoder_sa = Rectangle((1, 4.2), 1, 0.6, edgecolor='blue', facecolor='lightblue', lw=1.5)
ax.add_patch(encoder_sa)
ax.text(1.5, 4.5, 'Self-Attn', horizontalalignment='center', fontsize=10)

# Self-Attention (디코더 내부)
decoder_sa = Rectangle((7, 4.2), 1, 0.6, edgecolor='green', facecolor='lightgreen', lw=1.5)
ax.add_patch(decoder_sa)
ax.text(7.5, 4.5, 'Self-Attn', horizontalalignment='center', fontsize=10)

# 인코더-디코더 Attention (크로스-Attention)
ax.annotate("", xy=(4, 4.5), xytext=(6.5, 4.5),
            arrowprops=dict(arrowstyle="->", lw=2, color='red'))
ax.text(5.25, 4.7, '크로스-Attn', horizontalalignment='center', color='red', fontsize=10)

ax.axis('off')
plt.title('간략화된 트랜스포머 인코더-디코더 구조')
plt.show()
