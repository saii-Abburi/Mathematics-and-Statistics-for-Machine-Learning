import numpy as np

x = np.array([1., 2., 3.])
y = np.array([2., 4., 6.])
w = 0.0
rate = 0.05
for step in range(12):
    residual = w * x - y
    loss = np.mean(residual ** 2)
    gradient = 2 * np.mean(x * residual)
    print(step, round(w, 4), round(loss, 4))
    w -= rate * gradient
print('Learned weight:', round(w, 4))
