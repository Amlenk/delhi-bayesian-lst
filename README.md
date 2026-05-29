# Delhi NCR Land Surface Temperature (LST) Bayesian Trend Modeling & Projections

A rigorous, statistics-driven data science pipeline analyzing decadal land surface temperature (LST) trends in Delhi NCR (2015–2026). Utilizing Markov Chain Monte Carlo (MCMC) sampling via PyMC, this model estimates posterior warming distributions and projects probabilistic climate anomalies and ward-level heat stress breaches through 2029.

![Delhi Heat Analysis Projections](delhi_bayesian_lst_analysis.png)

## 📊 Project Methodology & Insights

* **Verified Satellite Anchors:** Grounded in verified thermal telemetry from Landsat satellites (released April 2026), capturing the rapid, non-linear shift in heat stress where the moderate heat stress threshold breach (26°C UTCI) expanded from 0 wards in 2015 to all 247 wards in March 2026.
* **Bayesian Linear Modeling:** Centered annual predictors to estimate intercept parameters ($\alpha$, representing baseline LST) and warming slope parameters ($\beta$, annual temperature increase rates) using weakly informative normal priors.
* **NUTS MCMC Sampling:** Executed sequential single-core sampling using the No-U-Turn Sampler (NUTS) over 2,000 draws and 1,000 tuning steps across multiple chains to bypass Windows multiprocessing issues and ensure high sampling efficiency.
* **Forward Probabilistic Forecasts:** Simulated posterior predictive distributions for a 3-year forward horizon (2027–2029) to calculate 94% High-Density Intervals (HDI) for projected March temperatures.

## 🛠️ Tech Stack & Libraries

* **Core Language:** Python 3.x
* **Probabilistic Programming:** PyMC (v5.x), ArviZ (posterior diagnostics, HDI calculation)
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn (generating publication-grade 3-panel distributions, bar charts, and violin forecasts)

## 📂 Project Structure

```
delhi_lst_bayesian/
├── delhi_bayesian_lst.py           # Core PyMC model building, sampling, and visualization script
├── test_new_data.py                # Pipeline validation and testing script
└── delhi_bayesian_lst_analysis.png # 3-panel Seaborn visual output dashboard
```

## 🚀 How to Run the Analysis

### 1. Prerequisites
Ensure you have Python installed, along with the required scientific libraries:
```bash
pip install numpy pandas pymc arviz matplotlib seaborn
```

### 2. Run the Pipeline
Execute the main script to run the NUTS sampler, generate posterior diagnostics, and export the analysis dashboard:
```bash
python delhi_bayesian_lst.py
```

### 3. Review the Output
The pipeline will output a comprehensive terminal summary of posterior parameter means and HDI bounds, and save a 300 DPI publication-grade graphic as `delhi_bayesian_lst_analysis.png`.

## 📈 Model Output Metrics

* **Posterior Slope ($\beta$):** $\approx +0.25^\circ\text{C/year}$ (representing clear decadal warming patterns).
* **posterior Trend Band:** 94% High-Density Interval (HDI) calculated and plotted around the mean regression line.
* **Forecast (2027-2029):** Violin distributions modeling continuous probabilities of heat threshold breaches.
