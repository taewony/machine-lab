"""
학생 실습 파일
원본 노트북 셀: 90
실습 단위: 문장 길이에 따른 성능 차이 시뮬레이션

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 문장 길이에 따른 성능 차이 시뮬레이션
import matplotlib.pyplot as plt

sentence_lengths = [5, 10, 20, 50, 100, 200]
rnn_accuracy = [95, 90, 75, 50, 25, 10]      # 길어질수록 급격히 감소
lstm_accuracy = [95, 94, 92, 88, 82, 75]    # 천천히 감소

plt.figure(figsize=(10, 6))
plt.plot(sentence_lengths, rnn_accuracy, 'r-o', label='RNN (기억 상실)', linewidth=2)
plt.plot(sentence_lengths, lstm_accuracy, 'b-s', label='LSTM (선택적 기억)', linewidth=2)
plt.xlabel('문장 길이 (단어 수)')
plt.ylabel('정확도 (%)')
plt.title('문장 길이별 성능 비교: LSTM vs RNN')
plt.legend()
plt.grid(True, alpha=0.3)

# 핵심 포인트 표시
plt.annotate('RNN: 긴 문장에서 기억 상실!',
             xy=(100, 25), xytext=(120, 40),
             arrowprops=dict(arrowstyle='->', color='red'))
plt.annotate('LSTM: 긴 문장도 OK!',
             xy=(100, 82), xytext=(120, 90),
             arrowprops=dict(arrowstyle='->', color='blue'))

plt.show()
print("LSTM이 긴 텍스트에서 훨씬 우수한 성능을 보여줍니다!")
