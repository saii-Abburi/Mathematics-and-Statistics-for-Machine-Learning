import numpy as np

x = np.array([2, 4, 6])

print('Mean:', x.mean(), 'Variance:', x.var())
print('Dot:', np.dot([2, 3], [4, 5]))
print('Correlation:', np.corrcoef(x, x * 2)[0, 1])

w = 3.0
for step in range(5):
    w -= 0.1 * 2 * w
    print(step, round(w, 3), round(w * w, 3))
