#!/usr/bin/env python
# coding: utf-8

# CODE 8-3
# 선 그래프 겹쳐 그리기 (line graph)

import matplotlib.pyplot as plt

year = [2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]
seoul = [12.1,12,12.2,12.5,13.4,13.6,13.6,13,12.9,13.5,13.2,13.7,13.2]
jeju = [15.6,15.6,15.7,16.5,16.2,16.7,17,16.8,16.6,16.8,16.7,17.5,17]

plt.figure(figsize=(6,4))
plt.plot(year, seoul, label='seoul')
plt.plot(year, jeju, label='jeju')
plt.ylim(10, 20)
plt.title('temperature')
plt.xlabel('year')
plt.legend()
plt.show()
