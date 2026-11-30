import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

# Data
heads = 8
tails = 2

# Prior
alpha_prior = 1
beta_prior = 1

# Posterior
alpha_post = alpha_prior + heads
beta_post = beta_prior + tails

# Plot
x = np.linspace(0,1,1000)
posterior = beta.pdf(x, alpha_post, beta_post)

plt.plot(x, posterior)
plt.title("Posterior Distribution (Beta 9,3)")
plt.xlabel("Probability of Heads")
plt.ylabel("Density")
plt.show()

print("Posterior Mean:", alpha_post/(alpha_post+beta_post))