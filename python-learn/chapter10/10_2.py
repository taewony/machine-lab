#!/usr/bin/env python
# coding: utf-8

# 코드 10-21

# In[ ]:


class Student:
  def __init__(self, name, computer):
    self.name = name
    self.computer = computer

  def set_computer(self, computer):
    self.computer = computer

  def get_name(self):
    return self.name

# 코드 10-22

# In[ ]:


class Science(Student):
  def __init__(self, name, computer, science):
    super().__init__(name, computer)
    self.science = science

  def set_science(self, science):
    self.science = science

  def get_average(self):
    return (self.science+self.computer)/2

# 코드 10-23

# In[ ]:


class Liberalarts(Student):
  def __init__(self, name, computer, social):
    super().__init__(name, computer)
    self.social = social

  def set_social(self, social):
    self.social = social

  def get_average(self):
    return (self.social+self.computer)/2

# 코드 10-24

# In[ ]:


st1 = Science('hanbit1', 90, 80)

# 코드 10-25

# In[ ]:


print(st1.get_average())

# 코드 10-26

# In[ ]:


st1.set_computer(100)
print(st1.get_average())

# 코드 10-27

# In[ ]:


st2 = Liberalarts('hanbit2', 98, 88)
print(st2.get_average())
st2.set_social(96)
print(st2.get_name(), ':', st2.get_average())
