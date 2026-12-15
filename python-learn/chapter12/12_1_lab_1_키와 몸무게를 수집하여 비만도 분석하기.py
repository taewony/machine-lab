#!/usr/bin/env python
# coding: utf-8

# 코드 12-15

# In[ ]:


!sudo apt-get install -y fonts-nanum
!sudo fc-cache -fv
!rm -rf ~/.cache/matplotlib

# In[ ]:


path = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
import matplotlib.font_manager as fm
font9 = fm.FontProperties(fname=path, size=9)
font11 = fm.FontProperties(fname=path, size=11)

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google.colab import auth
auth.authenticate_user()
import gspread
from oauth2client.client import GoogleCredentials
from google.auth import default
creds, _ = default()
gc = gspread.authorize(creds)
url = '스프레드시트 URL'   # 복사한 스프레드시트 URL 붙이기
worksheet = gc.open_by_url(url).sheet1
rows = worksheet.get_all_values()
df = pd.DataFrame.from_records(rows[1:], columns=rows[0])

display(df)

# In[ ]:


df['키'] = df['키'].astype(int)
df['몸무게'] = df['몸무게'].astype(int)

# In[ ]:


plt.figure(figsize=(5,3))
plt.scatter(df['키'], df['몸무게'])
for _, row in df.iterrows():
  plt.annotate(row['이름'], xy=(row['키'],row['몸무게']), xytext=(5,-10), \
  textcoords='offset points', fontproperties=font9)
plt.xlim(163,178)
plt.ylim(43,95)
plt.xlabel('키', fontproperties=font11)
plt.ylabel('몸무게', fontproperties=font11)
plt.show()

# In[ ]:


df['체질량지수'] = df['몸무게'] / ((df['키']/100.0)*(df['키']/100.0))

df['판정'] = np.where(df['체질량지수']<18.5, '저체중',
                   np.where(df['체질량지수']<23, '정상',
                      np.where(df['체질량지수']<25, '과체중',
                          np.where(df['체질량지수']<30, '1단계비만',
                              np.where(df['체질량지수']<35, '2단계비만', '고도비만')))))

display(df)

# In[ ]:


result = {'저체중':0,'정상':0,'과체중':0,'1단계비만':0,'2단계비만':0,'고도비만':0}

for x in df['판정']:
  result[x] = result[x] + 1

plt.figure(figsize=(5,3))
ind = np.arange(len(result))
plt.bar(ind, result.values(), width=0.7)
plt.xticks(ind, result.keys(), fontproperties=font9)
plt.show()
