#!/usr/bin/env python
# coding: utf-8

# 코드 12-1

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 코드 12-2

# In[ ]:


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

# 코드 12-3

# In[ ]:


display(df)

# 코드 12-4

# In[ ]:


df.rename(columns={'자격증 점수(기사:1000,산업기사:900,기능사:800)':'자격증 점수'},\
          inplace=True)
df.rename(columns={'희망 업무(복수 가능)':'희망 업무'}, inplace=True)
display(df)

# 코드 12-5

# In[ ]:


df['자격증 점수'] = df['자격증 점수'].astype(int)
df['토익 점수'] = df['토익 점수'].astype(int)

# 코드 12-6

# In[ ]:


df.drop(columns='타임스탬프', inplace=True)
display(df)

# 코드 12-7

# In[ ]:


df['합계'] = df['자격증 점수'] + df['토익 점수']
display(df)

# 코드 12-8

# In[ ]:


df['결과'] = np.where(df['합계']>=1500, '합격', '불합격')
display(df)

# 코드 12-9

# In[ ]:


display(df[df['결과']=='합격'])

# 코드 12-10

# In[ ]:


df.to_csv('result.csv', index=False)

# 코드 12-11

# In[ ]:


desired_work = {'개발':0, '기획':0, '경영':0, '영업':0}

# 코드 12-12

# In[ ]:


for s in df['희망 업무']:
  for a in s.split(', '):
    desired_work[a] += 1

# 코드 12-13

# In[ ]:


for key, value in desired_work.items():
  print(key, value)

# 코드 12-14

# In[ ]:


!sudo apt-get install -y fonts-nanum
!sudo fc-cache -fv
!rm -rf ~/.cache/matplotlib
path = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
import matplotlib.font_manager as fm
font9 = fm.FontProperties(fname=path, size=9)
ind = np.arange(len(desired_work))
plt.figure(figsize=(5,3))
plt.bar(ind, desired_work.values())
plt.xticks(ind, desired_work.keys(), fontproperties=font9)
plt.show()
