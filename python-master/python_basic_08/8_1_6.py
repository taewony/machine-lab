
# CODE 8-6
# 산점도 그리기

import matplotlib.pyplot as plt

year = [2000, 2005, 2010, 2015, 2020]
single_person = [15.5, 20.0, 23.9, 27.2, 31.7]
baby_born = [640089, 438707, 470171, 438420, 272337]

plt.figure(figsize=(7,4))
plt.scatter(single_person, baby_born)
plt.xlabel('single-person household ratio')
plt.ylabel('the number of babies born')
plt.show()
