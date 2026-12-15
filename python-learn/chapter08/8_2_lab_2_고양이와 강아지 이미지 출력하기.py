#!/usr/bin/env python
# coding: utf-8

# 코드 8-21

# In[ ]:


import matplotlib.pyplot as plt
import os

imgs = os.listdir('catdog')

plt.figure(figsize=(5,5))
for i in range(len(imgs)):
  plt.subplot(3,3,i+1)
  img = plt.imread(os.path.join('catdog', imgs[i]))
  plt.imshow(img)
  plt.axis('off')

plt.show()
