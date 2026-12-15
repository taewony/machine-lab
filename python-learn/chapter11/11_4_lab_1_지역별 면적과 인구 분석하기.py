#!/usr/bin/env python
# coding: utf-8

# 코드 11-52

# In[ ]:


!sudo apt-get install -y fonts-nanum
!sudo fc-cache -fv
!rm -rf ~/.cache/matplotlib
path = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
import matplotlib.font_manager as fm
font9 = fm.FontProperties(fname=path, size=9)
font11 = fm.FontProperties(fname=path, size=11)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# In[ ]:


df1 = pd.read_csv('지역별면적.csv', encoding='EUC-KR')
df2 = pd.read_csv('지역별인구수.csv', encoding='EUC-KR')

df = pd.merge(df1, df2, on='지역')

# In[ ]:


df['인구밀도'] = df['총인구수'] / df['면적']
display(df[df['인구밀도']>=2000])
ind = np.arange(len(df))
plt.figure(figsize=(5,3))
plt.bar(ind, df['인구밀도'])
plt.xlabel('지역', fontproperties=font11)
plt.ylabel('인구밀도', fontproperties=font11)
plt.xticks(ind, df['지역'], rotation='vertical', fontproperties=font9)
plt.show()
