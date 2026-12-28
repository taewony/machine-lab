"""
학생 실습 파일
원본 노트북 셀: 74
실습 단위: Self-Attention 히트맵 예제

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# Self-Attention 히트맵 예제
import matplotlib.pyplot as plt
import numpy as np

# 문장: "AI learns to understand language"
words = ["AI", "learns", "to", "understand", "language"]
attention_matrix = np.array([
    [0.9, 0.1, 0.0, 0.0, 0.0],  # AI -> AI(높음), learns(낮음)
    [0.2, 0.7, 0.1, 0.0, 0.0],  # learns -> learns(높음), AI(중간)
    [0.0, 0.3, 0.6, 0.1, 0.0],  # to -> to(높음), learns(중간)
    [0.1, 0.0, 0.1, 0.7, 0.1],  # understand -> understand(높음)
    [0.0, 0.0, 0.0, 0.4, 0.6],  # language -> language(높음), understand(중간)
])

plt.figure(figsize=(8, 6))
plt.imshow(attention_matrix, cmap='Blues')
plt.xticks(range(len(words)), words, rotation=45)
plt.yticks(range(len(words)), words)
plt.title('Self-Attention 히트맵: 단어들의 관계도')
plt.colorbar()

# 각 셀에 수치 표시
for i in range(len(words)):
    for j in range(len(words)):
        plt.text(j, i, f'{attention_matrix[i,j]:.1f}',
                ha='center', va='center', color='red', fontweight='bold')

plt.show()
print("밝은 색일수록 강한 관계를 의미합니다!")
