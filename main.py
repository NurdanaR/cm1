import numpy as np
import math
import matplotlib.pyplot as plt

x = np.linspace(0.5, 1.5, 1000)

y1 = np.tan(x)
y2 = x**2

plt.figure(figsize=(8,6))
plt.plot(x, y1, label='y = tan(x)')
plt.plot(x, y2, label='y = x^2')

plt.ylim(-1, 3)

plt.scatter(0.9, np.tan(0.9), color='red', label='Intersection ~ x=0.9')

plt.xlabel('x')
plt.ylabel('y')
plt.title('Graphical estimation of root of tan(x) = x^2')
plt.legend()
plt.grid(True)
plt.show()

