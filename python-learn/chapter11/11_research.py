#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

# In[ ]:


n = 5000
nc = 0
point= np.random.rand(n, 2)

# In[ ]:


plt.figure(figsize=(5,5))
for i in range(n):
  x, y = point[i][0], point[i][1]
  line = np.sqrt(x**2 + y**2)
  if line<1:
    color = 'r'
    nc = nc+1
  else:
    color = 'y'
  plt.scatter(x, y, s=0.2, c=color)
plt.xlim(0,1)
plt.ylim(0,1)
plt.show()

# In[ ]:


print(4 * nc / n)
