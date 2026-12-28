"""
학생 실습 파일
원본 노트북 셀: 103
실습 단위: 한글 폰트 설치 및 Matplotlib 설정 (Colab 환경)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 한글 폰트 설치 및 Matplotlib 설정 (Colab 환경)
# 1. 시스템 업데이트 및 Nanum 폰트 설치
# Notebook command (run in terminal if needed): apt-get update -qq
# Notebook command (run in terminal if needed): apt-get install -qq fonts-nanum fonts-nanum-extra
# Notebook command (run in terminal if needed): fc-cache -fv

# 2. 캐시 삭제 (필요한 경우)
# Notebook command (run in terminal if needed): rm -rf ~/.cache/matplotlib

# 3. Matplotlib 설정 변경
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# NanumGothic 폰트 경로 (대부분의 Colab 환경에서 사용 가능)
font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
# 폰트가 정상적으로 설치되었는지 확인
print("폰트 경로 존재 여부:", fm.findfont('NanumGothic'))

# 폰트 속성을 가져와서 설정
font_prop = fm.FontProperties(fname=font_path)
plt.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
plt.rcParams['axes.unicode_minus'] = False

# 4. 테스트 그래프 그리기 (한글이 제대로 표시되는지 확인)
plt.figure(figsize=(6, 4))
plt.plot([1,2,3], [4,5,6])
plt.xlabel('입력값')
plt.ylabel('출력값')
plt.title('테스트 그래프')
plt.show()
