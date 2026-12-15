#!/usr/bin/env python
# coding: utf-8

# 코드 10-1

# In[ ]:


balance = 0

def deposit(amount):
  global balance
  balance += amount
  return balance

def withdraw(amount):
  global balance
  balance -= amount
  return balance

print(deposit(100))
print(withdraw(30))

# 코드 10-2

# In[ ]:


balance1 = 0
balance2 = 0

def deposit1(amount):
  global balance1
  balance1 += amount
  return balance1

def withdraw1(amount):
  global balance1
  balance1 -= amount
  return balance1

def deposit2(amount):
  global balance2
  balance2 += amount
  return balance2

def withdraw2(amount):
  global balance2
  balance2 -= amount
  return balance2

print(deposit1(100))
print(withdraw1(30))

print(deposit2(70))
print(withdraw2(20))

# 코드 10-3

# In[ ]:


class Account:
  def __init__(self):
    self.balance = 0

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

a1 = Account()
print(a1.deposit(100))
print(a1.withdraw(30))

a2 = Account()
print(a2.deposit(70))
print(a2.withdraw(20))

# 코드 10-4

# In[ ]:


class Account:
  balance = 0

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

# 코드 10-5

# In[ ]:


a1 = Account()

# 코드 10-6

# In[ ]:


print(a1.deposit(100))

# 코드 10-7

# In[ ]:


print(a1.withdraw(30))

# 코드 10-8

# In[ ]:


a2 = Account()
print(a2.deposit(70))
print(a2.withdraw(20))

# 코드 10-9

# In[ ]:


class Account:
  def __init__(self):
    self.balance = 0

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

# 코드 10-10

# In[ ]:


a1 = Account()

# 코드 10-11

# In[ ]:


class Account:
  def __init__(self, amount):
    self.balance = amount

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

# 코드 10-12

# In[ ]:


a1 = Account(50)

# 코드 10-13

# In[ ]:


print(a1.deposit(100))

# 코드 10-14

# In[ ]:


a2 = Account()

# 코드 10-15

# In[ ]:


class Account:
  def __init__(self, amount=0):
    self.balance = amount

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

a1 = Account(50)
print(a1.deposit(70))

a2 = Account()
print(a2.deposit(100))

# 코드 10-16

# In[ ]:


class Account:
  def __init__(self, amount=0):
    self.balance = amount

  def deposit(self, amount):
    self.balance += amount
    return self.balance

  def withdraw(self, amount):
    self.balance -= amount
    return self.balance

a1 = Account(50)
a1.balance = 30
print(a1.balance)

# 코드 10-17

# In[ ]:


class Account:
  def __init__(self, amount=0):
    self.__balance = amount

  def deposit(self, amount):
    self.__balance += amount
    return self.__balance

  def withdraw(self, amount):
    self.__balance -= amount
    return self.__balance

a1 = Account(50)
print(a1.__balance)

# 코드 10-18

# In[ ]:


class Account:
  def __init__(self, amount=0):
    self.__balance = amount

  def deposit(self, amount):
    self.__balance += amount
    return self.__balance

  def withdraw(self, amount):
    self.__balance -= amount
    return self.__balance

  def get_balance(self):
    return self.__balance

a1 = Account(50)
print(a1.get_balance())
