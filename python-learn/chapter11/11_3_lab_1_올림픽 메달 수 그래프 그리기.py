#!/usr/bin/env python
# coding: utf-8

# 코드 11-39

# In[ ]:


import pandas as pd
import matplotlib.pyplot as plt

# In[ ]:


df = pd.DataFrame({'nation': ['Korea', 'USA', 'Japan', 'France'],
                   'gold': [12, 36, 4, 6],
                   'silver': [10, 31, 3, 4],
                   'bronze': [11, 27, 7, 6]})
display(df)

# In[ ]:


plt.figure(figsize=(5,3))
plt.bar(df['nation'], df['gold'], color='gold', label='gold')
plt.bar(df['nation'], df['silver'], color='silver', bottom=df['gold'], label='silver')
plt.bar (df['nation'], df['bronze'], color='darkorange',
         bottom=df['gold']+df['silver'], label='bronze')
plt.legend()
plt.ylabel('number of medals')
plt.show()
