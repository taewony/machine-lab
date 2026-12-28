#!/usr/bin/env python
# coding: utf-8

# CODE 8-4
# 막대 그래프 그리기

import matplotlib.pyplot as plt

season = ['spring', 'summer', 'autumn', 'winter']
precipitation = [330.5, 612.8, 256.4, 13.3]

plt.figure(figsize=(5,3))
plt.bar(season, precipitation)
plt.title('precipitation')
plt.ylabel('mm')
plt.show()
