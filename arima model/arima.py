import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np

data_train_a = pd.read_csv('cpu-train-a.csv', parse_dates=[0])

if 'datetime' in data_train_a.columns:
    data_train_a = data_train_a.set_index('datetime')
    # Set frequency to 'min' (minutes) to eliminate warnings
    data_train_a = data_train_a.asfreq('min')


plt.figure(figsize=(20,8))
plt.plot(data_train_a.index, data_train_a['cpu'], color='black')
plt.ylabel('CPU %')
plt.title('CPU Utilization - Train A')


series_a = pd.to_numeric(data_train_a['cpu'], errors='coerce')
series_a = series_a.replace([np.inf, -np.inf], np.nan).dropna()

d_order = 1 if series_a.diff().abs().sum() < series_a.abs().sum() else 0
order_a = (2, d_order, 2)
model_a = SARIMAX(series_a, order=order_a, enforce_stationarity=False, enforce_invertibility=False)
result_a = model_a.fit(method='lbfgs', maxiter=500, disp=False)

fitted_a = result_a.fittedvalues
forecast_a = result_a.get_forecast(steps=60)
forecast_mean_a = forecast_a.predicted_mean
forecast_ci_a = forecast_a.conf_int()

plt.figure(figsize=(20,8))
plt.plot(series_a.index[-100:], series_a[-100:], label='History (last 100)', color='black')
plt.plot(fitted_a.index[-100:], fitted_a[-100:], label='Fitted', color='tab:blue')
plt.title('Model Fit - Train A')
plt.ylabel('CPU %')
plt.legend()

plt.figure(figsize=(20,8))
plt.plot(series_a.index[-100:], series_a[-100:], label='History (last 100)', color='black')
plt.plot(range(len(series_a), len(series_a)+60), forecast_mean_a.values, label='Forecast (60)', color='tab:orange')
plt.fill_between(range(len(series_a), len(series_a)+60),
                 forecast_ci_a.iloc[:, 0].values,
                 forecast_ci_a.iloc[:, 1].values,
                 color='tab:orange', alpha=0.2, label='95% CI')
plt.title('Forecast - Train A')
plt.ylabel('CPU %')
plt.legend()



plt.show()