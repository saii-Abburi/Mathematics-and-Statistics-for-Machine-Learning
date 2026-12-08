import numpy as np

hours = np.array([1, 2, 3, 4, 5], dtype=float)
scores = np.array([40, 52, 63, 72, 88], dtype=float)
print('Mean:', hours.mean())
print('Median:', np.median(hours))
print('Population variance:', hours.var())
print('Sample variance:', hours.var(ddof=1))
print('Covariance:', np.cov(hours, scores, ddof=0)[0, 1])
print('Correlation:', np.corrcoef(hours, scores)[0, 1])

with_outlier = hours.copy()
with_outlier[-1] = 25
print('Outlier mean:', with_outlier.mean())
print('Outlier median:', np.median(with_outlier))
