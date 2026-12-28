"""
학생 실습 파일
원본 노트북 셀: 13
실습 단위: ① 나눔 폰트 설치

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# ① 나눔 폰트 설치
# Notebook command (run in terminal if needed): apt -qq -y install fonts-nanum

# ② matplotlib 캐시 삭제 (중요!)
import os
import shutil
from matplotlib import font_manager

font_dir = '/usr/share/fonts/truetype/nanum'
font_files = font_manager.findSystemFonts(fontpaths=font_dir)

for fpath in font_files:
    font_manager.fontManager.addfont(fpath)

# ③ 런타임 재시작 필요 없음! 여기서 바로 설정
import matplotlib.pyplot as plt
plt.rc('font', family='NanumGothic')
plt.rcParams['axes.unicode_minus'] = False
