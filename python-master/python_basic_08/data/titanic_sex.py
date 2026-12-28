# 필요한 라이브러리를 불러옵니다.
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 그래프에서 한글을 깨지지 않게 설정
# (운영체제 및 환경에 따라 다를 수 있으며, 필요한 폰트 설치 필요)
# Windows 사용자:
# plt.rc('font', family='Malgun Gothic')
# Mac 사용자:
# plt.rc('font', family='AppleGothic')
# Jupyter Notebook/Colab 사용자 (런타임 다시 시작 필요):
plt.rc('font', family='Malgun Gothic') # Colab 기본 한글 폰트 중 하나
plt.rcParams['axes.unicode_minus'] = False # 마이너스 부호 깨짐 방지

# 타이타닉 데이터를 불러옵니다.
# 'titanic.csv' 파일이 현재 코드가 실행되는 경로에 있다고 가정합니다.
try:
    df = pd.read_csv('titanic.csv')
except FileNotFoundError:
    print("Error: 'titanic.csv' 파일을 찾을 수 없습니다. 파일 경로를 확인해주세요.")
    # 파일이 없을 경우 더 이상 진행하지 않고 종료합니다.
    exit()


# 성별('Sex')에 따른 생존율('Survived')을 계산하고 시각화합니다.
# seaborn의 barplot은 기본적으로 y축 값의 평균을 계산하여 막대를 그립니다.
# Survived 컬럼은 0(사망), 1(생존)으로 되어 있으므로, 평균은 곧 생존 비율(생존율)이 됩니다.
sns.barplot(x='Sex', y='Survived', data=df)

# 그래프 제목과 축 라벨을 설정합니다.
plt.title('타이타닉 탑승객 성별에 따른 생존율')
plt.xlabel('성별')
plt.ylabel('생존율')
plt.ylim(0, 1) # y축 범위를 0부터 100%까지 (0~1)로 설정

# 그래프를 보여줍니다.
plt.show()