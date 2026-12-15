#!/usr/bin/env python
# coding: utf-8

# 코드 9-1

# In[ ]:


import numpy as np

arr = np.array([1, 2, 3, 4, 5])
print(arr)

# 코드 9-2

# In[ ]:


# import numpy as np

arr = np.array([1, 2, 3, 4, 5])
print(arr[1])    # 인덱싱
print(arr[1:4])  # 슬라이싱

# 코드 9-3

# In[ ]:


# import numpy as np

arr = np.array([[1,2,3], [4,5,6]])
print(arr)

# 코드 9-4

# In[ ]:


# import numpy as np

arr = np.array([[1,2,3], [4,5,6]])
print(arr[0,1], arr[1,2])

# 코드 9-5

# In[ ]:


# import numpy as np

arr = np.array([[1,2,3], [4,5,6]])
print(arr.shape)

# 코드 9-6

# In[ ]:


# import numpy as np

arr1 = np.array([1, 2, 3, 4, 5, 6])
arr2 = arr1.reshape(3,2)
print(arr1)
print(arr2)

# 코드 9-7

# In[ ]:


# import numpy as np

arr = np.array([2, 3, 4])
result = arr*2
print(result)

# 코드 9-8

# In[ ]:


# import numpy as np

arr1 = np.array([2, 3, 4])
arr2 = np.array([5, 6, 7])
result = arr1+arr2
print(result)

# 코드 9-9

# In[ ]:


# import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-1, 1, 100)
y = x**2

plt.figure(figsize=(5, 3))
plt.plot(x, y, label='y=x^2')
plt.legend()
plt.show()
