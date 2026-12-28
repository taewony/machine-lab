"""
학생 실습 파일
원본 노트북 셀: 75
실습 단위: 완전한 Self-Attention 구현 - 처음부터 끝까지

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 완전한 Self-Attention 구현 - 처음부터 끝까지

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

class SelfAttentionExplainer:
    #Self-Attention을 직관적으로 이해할 수 있는 클래스

    def __init__(self, d_model=512):
        self.d_model = d_model

    def step_by_step_attention(self, sentence):
        #단계별 Self-Attention 계산 과정 시연
        print("Self-Attention 단계별 분해!")
        print("=" * 50)

        words = sentence.split()
        vocab_size = len(words)

        # 1단계: 단어를 벡터로 변환 (임베딩)
        print("1단계: 단어 → 벡터 변환")
        embeddings = torch.randn(vocab_size, self.d_model)
        for i, word in enumerate(words):
            print(f"   {word}: {embeddings[i][:5].tolist()} ... (512차원)")

        # 2단계: Q, K, V 행렬 생성
        print("\n2단계: Query, Key, Value 생성")
        W_q = torch.randn(self.d_model, self.d_model)
        W_k = torch.randn(self.d_model, self.d_model)
        W_v = torch.randn(self.d_model, self.d_model)

        Q = embeddings @ W_q  # Query: "누구와 관련있나?"
        K = embeddings @ W_k  # Key: "나의 특성은?"
        V = embeddings @ W_v  # Value: "나의 실제 정보"

        print(f"   Q(Query): {Q.shape} - 각 단어의 '질문' 벡터")
        print(f"   K(Key): {K.shape} - 각 단어의 '특성' 벡터")
        print(f"   V(Value): {V.shape} - 각 단어의 '정보' 벡터")

        # 3단계: Attention Score 계산
        print("\n3단계: 관련도 점수 계산")
        scores = Q @ K.T / np.sqrt(self.d_model)  # 스케일링
        print(f"   점수 행렬: {scores.shape}")

        # 4단계: Softmax로 확률 변환
        print("\n4단계: 확률로 변환 (Softmax)")
        attention_weights = F.softmax(scores, dim=-1)

        # 시각화
        plt.figure(figsize=(10, 8))
        plt.imshow(attention_weights.detach().numpy(), cmap='Blues')
        plt.xticks(range(len(words)), words, rotation=45)
        plt.yticks(range(len(words)), words)
        plt.title('Self-Attention 가중치 히트맵')
        plt.colorbar()

        # 수치 표시
        for i in range(len(words)):
            for j in range(len(words)):
                plt.text(j, i, f'{attention_weights[i,j]:.2f}',
                        ha='center', va='center',
                        color='red' if attention_weights[i,j] > 0.3 else 'black')

        plt.tight_layout()
        plt.show()

        # 5단계: 최종 출력 계산
        print("\n5단계: 맥락 정보 통합")
        output = attention_weights @ V
        print(f"   최종 출력: {output.shape}")

        # 해석
        print("\n결과 해석:")
        for i, word in enumerate(words):
            top_attention = torch.argmax(attention_weights[i])
            top_word = words[top_attention]
            top_score = attention_weights[i, top_attention].item()
            print(f"   '{word}'는 '{top_word}'와 가장 관련 (점수: {top_score:.3f})")

        return output, attention_weights

# 실제 사용 예제
def run_attention_demo():
    #Self-Attention 데모 실행
    explainer = SelfAttentionExplainer()

    # 예제 문장들
    sentences = [
        "The cat sat on the mat",
        "AI learns to understand language",
        "Transformer models revolutionized NLP"
    ]

    for sentence in sentences:
        print(f"\n문장 분석: '{sentence}'")
        output, weights = explainer.step_by_step_attention(sentence)
        print("-" * 60)

# 실제 PyTorch Multi-Head Attention 사용법
class PracticalAttentionExample:
    #실무에서 사용하는 Multi-Head Attention

    def __init__(self):
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            batch_first=True
        )

    def text_classification_with_attention(self):
        #텍스트 분류에 Attention 적용 예제
        print("실무 예제: 텍스트 감정 분석")

        # 가상의 텍스트 데이터 (배치 크기=2, 시퀀스 길이=10, 임베딩=512)
        batch_size, seq_len, embed_dim = 2, 10, 512
        text_embeddings = torch.randn(batch_size, seq_len, embed_dim)

        # Multi-Head Attention 적용
        attn_output, attn_weights = self.multihead_attn(
            text_embeddings, text_embeddings, text_embeddings
        )

        print(f"입력 shape: {text_embeddings.shape}")
        print(f"Attention 출력: {attn_output.shape}")
        print(f"Attention 가중치: {attn_weights.shape}")

        # 감정 분류를 위한 간단한 분류기
        classifier = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 3)  # 긍정, 부정, 중립
        )

        # 시퀀스의 평균을 사용 (간단한 풀링)
        pooled = attn_output.mean(dim=1)  # [batch_size, embed_dim]
        predictions = classifier(pooled)  # [batch_size, 3]

        print(f"감정 예측 결과: {predictions.shape}")
        print("0: 부정, 1: 중립, 2: 긍정")

        return predictions

# 실행
print("Self-Attention 마스터 클래스!")
print("=" * 50)

# 1. 기본 이해
run_attention_demo()

# 2. 실무 적용
practical = PracticalAttentionExample()
practical.text_classification_with_attention()

print("\n축하합니다! 이제 Self-Attention의 진정한 의미를 아시겠죠?")
print("다음 단계: HuggingFace Transformers로 실제 모델 사용하기!")
