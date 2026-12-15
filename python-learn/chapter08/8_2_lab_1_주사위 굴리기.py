#!/usr/bin/env python
# coding: utf-8

# 코드 8-20

# In[ ]:


import matplotlib.pyplot as plt
import random

dice1 = plt.imread('dice1.png')
dice2 = plt.imread('dice2.png')
dice3 = plt.imread('dice3.png')
dice4 = plt.imread('dice4.png')
dice5 = plt.imread('dice5.png')
dice6 = plt.imread('dice6.png')
dices = [dice1,dice2,dice3,dice4,dice5,dice6]

plt.figure(figsize=(4.5,2))
for i in range(2):
  plt.subplot(1, 2, i+1)
  select = random.randint(0,len(dices)-1)
  plt.imshow(dices[select])
  plt.axis('off')
  plt.show()
