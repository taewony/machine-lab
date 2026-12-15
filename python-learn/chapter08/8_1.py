#!/usr/bin/env python
# coding: utf-8

# 코드 8-1

# In[ ]:


import matplotlib.pyplot as plt

year = [2014,2015,2016,2017,2018,2019,2020,2021,2022]
gdp = [3079.9,3250.1,3398.8,3574,3678.2,3721.8,3744,4003.6,4165.5]

plt.plot(year, gdp)
plt.show()

# 코드 8-2

# In[ ]:


# import matplotlib.pyplot as plt

year = [2014,2015,2016,2017,2018,2019,2020,2021,2022]
gdp = [3079.9,3250.1,3398.8,3574,3678.2,3721.8,3744,4003.6,4165.5]

plt.figure(figsize=(5,3))
plt.plot(year, gdp, 'g.-')
plt.title('GDP per capita')
plt.xlabel('years')
plt.ylabel('ten thousand won')
plt.ylim(2500, 4500)
plt.show()

# 코드 8-3

# In[ ]:


# import matplotlib.pyplot as plt

year = [2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]
seoul = [12.1,12,12.2,12.5,13.4,13.6,13.6,13,12.9,13.5,13.2,13.7,13.2]
jeju = [15.6,15.6,15.7,16.5,16.2,16.7,17,16.8,16.6,16.8,16.7,17.5,17]

plt.figure(figsize=(5,3))
plt.plot(year, seoul, label='seoul')
plt.plot(year, jeju, label='jeju')
plt.ylim(10, 20)
plt.title('temperature')
plt.xlabel('year')
plt.legend()
plt.show()

# 코드 8-4

# In[ ]:


# import matplotlib.pyplot as plt

season = ['spring', 'summer', 'autumn', 'winter']
precipitation = [330.5, 612.8, 256.4, 13.3]

plt.figure(figsize=(5,3))
plt.bar(season, precipitation)
plt.title('precipitation')
plt.ylabel('mm')
plt.show()

# 코드 8-5

# In[ ]:


# import matplotlib.pyplot as plt

preci = {'spring':330.5, 'summer':612.8, 'autumn':256.4, 'winter':13.3}

plt.figure(figsize=(5,3))
plt.bar(preci.keys(), preci.values())
plt.title('precipitation')
plt.ylabel('mm')
plt.show()

# 코드 8-6

# In[ ]:


# import matplotlib.pyplot as plt

year = [2000, 2005, 2010, 2015, 2020]
single_person = [15.5, 20.0, 23.9, 27.2, 31.7]
baby_born = [640089, 438707, 470171, 438420, 272337]

plt.figure(figsize=(5,3))
plt.scatter(single_person, baby_born)
plt.xlabel('single-person household ratio')
plt.ylabel('the number of babies born')
plt.show()

# 코드 8-7

# In[ ]:


# import matplotlib.pyplot as plt

height = [156.9,159.9,153.5,151.2,154.6,168.3,165,154.7,146,152.4]
weight = [48.7,58.5,48.4,39,58.9,80.8,59.3,49.4,35.3,51.8]
gender = ['f','f','f','f','f','m','m','m','m','m']

plt.figure(figsize=(5,3))
plt.scatter(height, weight)
plt.xlabel('height')
plt.ylabel('weight')
plt.show()

# 코드 8-8

# In[ ]:


# import matplotlib.pyplot as plt

height = [156.9,159.9,153.5,151.2,154.6,168.3,165,154.7,146,152.4]
weight = [48.7,58.5,48.4,39,58.9,80.8,59.3,49.4,35.3,51.8]
gender = ['f','f','f','f','f','m','m','m','m','m']
colors = ['r' if a=='f' else 'b' for a in gender]

plt.figure(figsize=(5,3))
plt.scatter(height, weight, c=colors)
plt.xlabel('height')
plt.ylabel('weight')
plt.show()

# 코드 8-9

# In[ ]:


# import matplotlib.pyplot as plt

name = ['Jessica', 'Liam', 'Sophia']
x = [75, 92, 83]
y = [79, 89, 90]

plt.figure(figsize=(5,3))
plt.scatter(x, y)
plt.annotate(name[0],(x[0],y[0]),xytext=(5,-10),textcoords='offset points')
plt.annotate(name[1],(x[1],y[1]),xytext=(5,-10),textcoords='offset points')
plt.annotate(name[2],(x[2],y[2]),xytext=(5,-10),textcoords='offset points')
plt.xlim(73, 95)
plt.ylim(75, 93)
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# 코드 8-10

# In[ ]:


# import matplotlib.pyplot as plt

name = ['Jessica', 'Liam', 'Sophia']
x = [75, 92, 83]
y = [79, 89, 90]

plt.figure(figsize=(5,3))
plt.scatter(x, y)
for i in range(len(name)):
  plt.annotate(name[i],xy=(x[i],y[i]),xytext=(5,-10),textcoords='offset points')
plt.xlim(73, 95)
plt.ylim(75, 93)
plt.xlabel('X')
plt.ylabel('Y')
plt.show()

# 코드 8-11

# In[ ]:


# import matplotlib.pyplot as plt

temperature = [6,2.2,4.6,7.7,8,9.2,11.7,12.5,10.3,13.5,
               15.2,5.9,2.9,9.2,8.6,4.6,7.2,7.7,8.3,9.5,
               13,17,17.4,12.5,12.5,9.4,7.3,9.2,11.8,13.3,15]

plt.figure(figsize=(5,3))
plt.hist(temperature, bins=15, alpha=0.5)
plt.xlabel('temperature')
plt.ylabel('frequency')
plt.show()
