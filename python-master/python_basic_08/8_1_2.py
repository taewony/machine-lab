# CODE 8-2
# 선 그래프 꾸미기 (line graph)

import matplotlib.pyplot as plt

year = [2014,2015,2016,2017,2018,2019,2020,2021,2022]
gdp = [3079.9,3250.1,3398.8,3574,3678.2,3721.8,3744,4003.6,4165.5]

plt.figure(figsize=(5,3))
plt.plot(year, gdp, 'g.-')
plt.title('GDP per capita')
plt.xlabel('years')
plt.ylabel('ten thousand won')
plt.ylim(2500, 4500)
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(year, gdp, 'g.-')
plt.title('GDP per capita (South Korea)')
plt.xlabel('Year')
plt.ylabel('Ten thousand won')
plt.xticks(year)          # 모든 연도가 정수 눈금으로 표시되도록 설정
plt.ylim(2500, 4500)
plt.grid(True, linestyle='--', alpha=0.5)  # 배경 격자선 추가로 가독성 향상
plt.show()
