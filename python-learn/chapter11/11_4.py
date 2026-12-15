#!/usr/bin/env python
# coding: utf-8

# 코드 11-40

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('precipitation.csv')
display(df)

# 코드 11-41

# In[ ]:


plt.figure(figsize=(6,4))
plt.bar(df['year'], df['spring'], label='spring')
plt.bar(df['year'], df['summer'], bottom=df['spring'], label='summer')
plt.bar(df['year'], df['autumn'], bottom=(df['spring']+df['summer']), label='autumn')
plt.bar(df['year'], df['winter'], bottom=(df['spring']+df['summer']+df['autumn']), label='winter')
plt.ylabel('precipitation')
plt.xlabel('year')
plt.legend()
plt.show()

# 코드 11-42

# In[ ]:


df['sum'] = df['spring']+df['summer']+df['autumn']+df['winter']
display(df)

# 코드 11-43

# In[ ]:


df.to_csv('precipitation_out.csv')

# 코드 11-44

# In[ ]:


df.to_csv('precipitation_out.csv', index=False)

# 코드 11-45

# In[ ]:


# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

df = pd.read_csv('학급당학생수.csv')
display(df)

# 코드 11-46

# In[ ]:


df = pd.read_csv('학급당학생수.csv', encoding='EUC-KR')
display(df)

# 코드 11-47

# In[ ]:


display(df.head())
display(df.tail())

# 코드 11-48

# In[ ]:


print(df.shape)

# 코드 11-49

# In[ ]:


!sudo apt-get install -y fonts-nanum
!sudo fc-cache -fv
!rm -rf ~/.cache/matplotlib

# 코드 11-50

# In[ ]:


path = '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf'
import matplotlib.font_manager as fm
font10 = fm.FontProperties(fname=path, size=10)

# 코드 11-51

# In[ ]:


ind = np.arange(len(df))
plt.figure(figsize=(5,3))
plt.plot(ind, df['서울특별시'], label='seoul')
plt.plot(ind, df['제주특별자치도'], label='jeju')
plt.xticks(ind, df['시점'])
plt.ylim(15, 30)
plt.legend()
plt.xlabel('연도', fontproperties=font10)
plt.ylabel('학습당 학생 수', fontproperties=font10)
plt.xticks(rotation='vertical')
plt.show()
