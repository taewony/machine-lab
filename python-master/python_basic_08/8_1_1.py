# CODE 8-1
# 선 그래프 그리기 (line graph)

import matplotlib.pyplot as plt

year_x = [2014,2015,2016,2017,2018,2019,2020,2021,2022]
gdp_y = [3079.9,3250.1,3398.8,3574,3678.2,3721.8,3744,4003.6,4165.5]

plt.plot(year_x, gdp_y)
plt.show()