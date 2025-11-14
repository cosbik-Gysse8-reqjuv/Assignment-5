import numpy as np #there's a lot of useful math functions here

# Parameters
n_draws = 1000        # Number of samples
dim = 4               # One for each variable
mean = np.zeros(dim)  # Mean is 0
cov = np.eye(dim)     # Variance is identity

# Simulate draws
samples = np.random.multivariate_normal(mean, cov, size=n_draws)

# Optional: separate columns for clarity
y = samples[:, 0]
x = samples[:, 1:]

beta1 = np.linalg.inv(np.cov(x.T)) @ np.cov(x.T, y)[0:3, 3]
beta0 = np.mean(y) - (np.mean(x, axis=0) @ beta1)

#results
print("Showing sample shape (self-test): ", samples.shape)  # (1000, 4)
print("Example draws: ", samples[:3])    # First 3 draws
print("Beta0:", beta0)
print("Beta1, Beta2, Beta3:", beta1)

# Compute residuals
u_hat = y - (beta0 + x @ beta1)  # y - (beta0 + beta1*x)
u_hat = u_hat[:, np.newaxis]
# Verify sum_i(x_j * u_hat) = 0 for each predictor
sum_predictors = np.sum(x * u_hat, axis=0)

print("Sum_i(x_j * u_hat) for each predictor:", sum_predictors)
