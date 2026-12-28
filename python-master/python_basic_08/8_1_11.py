
# CODE 8-11

import matplotlib.pyplot as plt

temperature = [6,2.2,4.6,7.7,8,9.2,11.7,12.5,10.3,13.5,
               15.2,5.9,2.9,9.2,8.6,4.6,7.2,7.7,8.3,9.5,
               13,17,17.4,12.5,12.5,9.4,7.3,9.2,11.8,13.3,15]

plt.figure(figsize=(6,4))
plt.hist(temperature, bins=15, alpha=0.5)
plt.xlabel('temperature')
plt.ylabel('frequency')
plt.show()
