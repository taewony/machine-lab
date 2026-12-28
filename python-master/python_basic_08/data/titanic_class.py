# 필요한 라이브러리를 불러옵니다.
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 그래프에서 한글을 깨지지 않게 설정 (이전 답변 참고)
# 사용 환경에 맞는 폰트 이름으로 'NanumBarunGothic' 부분을 변경하세요.
# Windows 사용자: 'Malgun Gothic'
# Mac 사용자: 'AppleGothic'
# Colab 사용자: 위에서 설치/재시작 후 'NanumBarunGothic' 등
try:
    plt.rc('font', family='Malgun Gothic') # 기본 설정 (Colab 사용자 고려)
    plt.rcParams['axes.unicode_minus'] = False # 마이너스 부호 깨짐 방지
except:
    print("경고: 한글 폰트 설정에 실패했습니다. 그래프에 한글이 깨져 보일 수 있습니다.")
    print("이전 답변의 한글 폰트 설정 가이드를 참고하여 폰트를 설치하고 코드를 수정해주세요.")


# 타이타닉 데이터를 불러옵니다.
# 'titanic.csv' 파일이 현재 코드가 실행되는 경로에 있다고 가정합니다.
try:
    df = pd.read_csv('titanic.csv')
except FileNotFoundError:
    print("오류: 'titanic.csv' 파일을 찾을 수 없습니다. 파일 경로를 확인해주세요.")
    exit() # 파일이 없을 경우 종료

# 객실 등급('Pclass')에 따른 생존율('Survived')을 분석합니다.
# 각 객실 등급별 생존율 평균을 계산합니다.
# Survived 컬럼은 0(사망), 1(생존)이므로 평균이 곧 생존율입니다.
survival_rate_by_pclass = df.groupby('Pclass')['Survived'].mean()

# 결과 출력 (선택 사항: 숫자로 먼저 확인해 볼 수 있습니다)
print("객실 등급별 생존율:")
print(survival_rate_by_pclass)
print("-" * 30)

# 객실 등급별 생존율을 막대 그래프로 시각화합니다.
# x='Pclass': x축은 객실 등급 (1, 2, 3)
# y='Survived': y축은 생존율 (seaborn이 평균을 자동으로 계산)
sns.barplot(x='Pclass', y='Survived', data=df)

# 그래프 제목과 축 라벨을 설정합니다.
plt.title('타이타닉 탑승객 객실 등급에 따른 생존율')
plt.xlabel('객실 등급')
plt.ylabel('생존율')
plt.ylim(0, 1) # y축 범위를 0부터 100%까지 (0~1)로 설정하여 비율을 명확히 합니다.

# x축 라벨을 1, 2, 3으로 명확하게 표시합니다. (seaborn이 Pclass를 카테고리로 인식)
plt.xticks([0, 1, 2], ['1등석', '2등석', '3등석'])


# 그래프를 보여줍니다.
plt.show()