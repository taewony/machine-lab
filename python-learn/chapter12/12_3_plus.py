#!/usr/bin/env python
# coding: utf-8

# 1. 구글 설문지 만들고 설문 조사하기

# 2. 설문 결과 스프레드시트로 만들기

# 3. 설문 결과 불러오기

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
from geopy.geocoders import Nominatim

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

display(df.head())

# 4. 데이터 시각화하기

# In[ ]:


path = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
import matplotlib.font_manager as fm
font9 = fm.FontProperties(fname=path, size=9)
font11 = fm.FontProperties(fname=path, size=11)

# In[ ]:


result = {'마라도':0,'만장굴':0,'한라산':0,'산굼부리':0,'정방폭포':0,'성산일출봉':0,'천지연폭포':0}

# In[ ]:


for x in df['방문한 관광지(복수 가능)']:
  for a in x.split(', '):
    result[a] += 1

# In[ ]:


for key, value in result.items():
  print(key, value)

# In[ ]:


ind = np.arange(len(result))
plt.figure(figsize=(6,3))
plt.bar(ind, result.values(), width=0.7)
plt.ylabel('방문자 수', fontproperties=font11)
plt.xticks(ind, result.keys(), fontproperties=font9)
plt.show()

# 5. 지오코딩으로 관광지 위치 정보 얻기

# In[ ]:


df = pd.DataFrame()
df['이름'] = result.keys()
df['방문자 수'] = result.values()

# In[ ]:


location = []

# In[ ]:


geolocator = Nominatim(user_agent='Jeju v1.0')
for _, row in df.iterrows():
  loc = geolocator.geocode(row['이름'])
  location.append([loc.latitude, loc.longitude])

# In[ ]:


df['위치'] = location

# In[ ]:


center = geolocator.geocode('제주도')
m = folium.Map(location=[center.latitude, center.longitude])

# In[ ]:


for _, row in df.iterrows():
  folium.Marker(row['위치'],
                tooltip=row['이름']+' 방문자 수: '+str(row['방문자 수'])).add_to(m)

m
