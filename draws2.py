#mostly just copied from draws.py (question a)
import numpy as np #there's a lot of useful math functions here
from scipy.stats import t, chi2 #so I can use t and chi2 distributions

# Parameters
n_draws = 1000        # Number of samples

# Simulate draws
y = np.random.normal(loc=1, scale=2, size=n_draws)  # std = sqrt(4) = 2
x1 = t.rvs(df=3, size=n_draws)
x2 = chi2.rvs(df=2, size=n_draws)
x3 = np.random.uniform(low=-1, high=1, size=n_draws)
samples = np.column_stack((y, x1, x2, x3))

y = samples[:, 0]
x = samples[:, 1:]

beta1 = np.linalg.inv(np.cov(x.T)) @ np.cov(x.T, y)[0:3, 3]
beta0 = np.mean(y) - (np.mean(x, axis=0) @ beta1)

#results 
print("Showing sample shape (self-test): ", samples.shape)  # should be (1000, 4)
print("Example draws: ", samples[:3])    # First 3 draws
print("Beta0:", beta0)
print("Beta1, Beta2, Beta3:", beta1)

# Compute residuals
u_hat = y - (beta0 + x @ beta1)  # y - (beta0 + beta1*x)
u_hat = u_hat[:, np.newaxis]
# Verify sum_i(x_j * u_hat) = 0 for each predictor
sum_predictors = np.sum(x * u_hat, axis=0)

print("Sum_i(x_j * u_hat) for each predictor:", sum_predictors)
