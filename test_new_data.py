import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

np.random.seed(42)

years = np.arange(2015, 2027)
lst_data = [29.1, 29.4, 29.9, 29.7, 29.2, 28.8, 30.8, 31.9, 30.1, 30.6, 31.4, 32.0]

year_start = 2015
x_obs = years - year_start
y_obs = np.array(lst_data)

with pm.Model() as model:
    alpha = pm.Normal("alpha", mu=29.0, sigma=2.0)
    beta = pm.Normal("beta", mu=0.2, sigma=0.2)
    sigma = pm.HalfNormal("sigma", sigma=1.0)
    mu = alpha + beta * x_obs
    y_likelihood = pm.Normal("y_likelihood", mu=mu, sigma=sigma, observed=y_obs)
    trace = pm.sample(draws=2000, tune=1000, chains=2, cores=1, target_accept=0.95, return_inferencedata=True, random_seed=42)

alpha_samples = trace.posterior["alpha"].values.flatten()
beta_samples = trace.posterior["beta"].values.flatten()
sigma_samples = trace.posterior["sigma"].values.flatten()

future_years = np.array([2027, 2028, 2029])
for y in future_years:
    x_future = y - year_start
    mu_future = alpha_samples + beta_samples * x_future
    lst_future = np.random.normal(mu_future, sigma_samples)
    mean_val = np.mean(lst_future)
    hdi_val = az.hdi(lst_future, prob=0.94)
    print(f"Year {y}: Mean = {mean_val:.4f}, 94% HDI = [{hdi_val[0]:.4f}, {hdi_val[1]:.4f}]")

slope_mean = np.mean(beta_samples)
slope_hdi = az.hdi(beta_samples, prob=0.94)
print(f"Slope (beta): Mean = {slope_mean:.4f}, 94% HDI = [{slope_hdi[0]:.4f}, {slope_hdi[1]:.4f}]")
