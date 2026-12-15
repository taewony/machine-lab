#!/usr/bin/env python
# coding: utf-8

# 코드 9-10

# In[ ]:


import matplotlib.pyplot as plt

year = [2006, 2009, 2012, 2015, 2018]
kor = [547, 546, 554, 524, 526]

plt.figure(figsize=(5, 3))
plt.plot(year, kor)
plt.ylim(500, 580)
plt.xlabel('year')
plt.ylabel('score')
plt.show()

# 코드 9-11

# In[ ]:


import numpy as np
# import matplotlib.pyplot as plt

year = [2006, 2009, 2012, 2015, 2018]
kor = [547, 546, 554, 524, 526]

ind = np.arange(len(year))

plt.figure(figsize=(5, 3))
plt.plot(ind, kor)
plt.xticks(ind, year)
plt.ylim(500, 580)
plt.xlabel('year')
plt.ylabel('score')
plt.show()

# 코드 9-12

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

nation = ['Korea', 'American', 'Japan', 'France']
men = [175.5, 176.9, 172.1, 178.6]
women = [163.2, 163.3, 158.5, 164.5]
ind = np.arange(len(nation))

plt.figure(figsize=(5, 3))
plt.bar(ind, men, color='b', label='men')
plt.bar(ind, women, color='r', label='women')
plt.ylim(130, 190)
plt.xticks(ind, nation)
plt.legend()
plt.show()

# 코드 9-13

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

nation = ['Korea', 'American', 'Japan', 'France']
men = [175.5, 176.9, 172.1, 178.6]
women = [163.2, 163.3, 158.5, 164.5]

ind = np.arange(len(nation))

plt.figure(figsize=(5, 3))
plt.bar(ind-0.2, men, color='b', width=0.4, label='men')
plt.bar(ind+0.2, women, color='r', width=0.4, label='women')
plt.ylim(130, 190)
plt.title('Height')
plt.ylabel('cm')
plt.xticks(ind, nation)
plt.legend()
plt.show()

# 코드 9-14

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

year = [2017, 2018, 2019, 2020, 2021]
spring = np.array([124.9, 383.5, 175.0, 173.7, 330.5])
summer = np.array([612.7, 620.6, 508.2, 1037.6, 612.8])
autumn = np.array([177.9, 351.3, 440.8, 270.4, 256.4])
winter = np.array([75.2, 68.7, 168.8, 47.8, 13.3])

plt.bar(year, spring, label='spring')
plt.bar(year, summer, label='summer')
plt.bar(year, autumn, label='autumn')
plt.bar(year, winter, label='winter')
plt.legend()
plt.show()

# 코드 9-15

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

year = [2017, 2018, 2019, 2020, 2021]
spring = np.array([124.9, 383.5, 175.0, 173.7, 330.5])
summer = np.array([612.7, 620.6, 508.2, 1037.6, 612.8])
autumn = np.array([177.9, 351.3, 440.8, 270.4, 256.4])
winter = np.array([75.2, 68.7, 168.8, 47.8, 13.3])

plt.bar(year, spring, label='spring')
plt.bar(year, summer, bottom=spring, label='summer')
plt.bar(year, autumn, bottom=spring+summer, label='autumn')
plt.bar(year, winter, bottom=spring+summer+autumn, label='winter')
plt.title('precipitation')
plt.xlabel('year')
plt.ylabel('mm')
plt.legend()
plt.show()

# 코드 9-16

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

x = np.linspace(-np.pi, np.pi*2, 100)

plt.subplot(2,1,1)
plt.plot(x, np.sin(x), label='sin')
plt.legend()
plt.subplot(2,1,2)
plt.plot(x, np.cos(x), label='cos')
plt.legend()
plt.show()

# 코드 9-17

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

math = np.array([75, 89, 75, 65, 79])
english = np.array([85, 80, 90, 75, 88])
korean = np.array([72, 90, 70, 88, 93])
x = ['math', 'english', 'korean']

plt.figure(figsize=(5, 3))
plt.bar(x, [np.mean(math), np.mean(english), np.mean(korean)])
plt.ylabel('score')
plt.show()

# 코드 9-18

# In[ ]:


# import numpy as np
# import matplotlib.pyplot as plt

x = np.random.randn(1000)

plt.figure(figsize=(5, 3))
plt.hist(x, bins=40, alpha=0.5)
plt.ylabel('frequency')
plt.show()

# 코드 9-19

# In[ ]:


# import numpy as np

score = np.array([71, 80, 60, 90, 65])
result = np.where(score>=90, 'A',
                  np.where(score>=80, 'B',
                           np.where(score>=70, 'C', 'D')))
print(result)
