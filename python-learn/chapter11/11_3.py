#!/usr/bin/env python
# coding: utf-8

# 코드 11-37

# In[ ]:


import pandas as pd

df = pd.DataFrame({'test': [45, 30, 40, 37, 48],
                   'assign1': [20, 17, 22, 18, 24],
                   'assign2': [19, 14, 18, 15, 25]})
display(df)
print(df.describe())

# 코드 11-38

# In[ ]:


import pandas as pd

df = pd.DataFrame({'온도': ['섭씨10도', '20', '15도'],
                   '높이': ['1,250미터', '740', '1,130미터']})
df['온도'] = df['온도'].str.strip() \
                       .str.rstrip('도') \
                       .str.lstrip('섭씨') \
                       .astype(int)
df['높이'] = df['높이'].str.strip() \
                       .str.rstrip('미터') \
                       .str.replace(',','') \
                       .astype(int)
display(df)
