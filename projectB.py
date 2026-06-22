import pandas as pd
import matplotlib
import numpy as np
import io

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Embedded dataset for standalone execution
csv_data = """date,sales
2026-01-15,10000
2026-02-20,12000
2026-03-10,14500
2026-04-05,13000
2026-05-18,16000
2026-06-22,17500
"""
df = pd.read_csv(io.StringIO(csv_data), parse_dates=['date']).sort_values('date')

# Group and aggregate explicitly on the target column using standard Month End frequency
df_month = df.set_index('date')[['sales']].resample('ME').sum().reset_index()
df_month['month_num'] = np.arange(len(df_month))
df_month['rolling_3'] = df_month['sales'].rolling(3).mean()

# Historical Baseline Visualization
plt.figure(figsize=(10, 4))
plt.plot(df_month['date'], df_month['sales'], label='Observed Sales', marker='o')
plt.plot(df_month['date'], df_month['rolling_3'], label='3-Month Moving Average', linestyle='--')
plt.legend()
plt.title('Aggregated Monthly Performance Trends')
plt.savefig('monthly_sales.png')
plt.close()

# Linear Trend Projections
X = df_month['month_num'].to_numpy()
y = df_month['sales'].to_numpy()
slope, intercept = np.polyfit(X, y, 1)

future_nums = np.arange(len(df_month), len(df_month) + 3)
preds = slope * future_nums + intercept

future_dates = pd.date_range(df_month['date'].iloc[-1] + pd.offsets.MonthBegin(), periods=3, freq='ME')
forecast = pd.DataFrame({'date': future_dates, 'predicted_sales': preds})

print("\n--- Out-of-Sample Projections ---")
print(forecast)

# Unified Forecast Plot
plt.figure(figsize=(10, 4))
plt.plot(df_month['date'], df_month['sales'], marker='o', label='Historical Data')
plt.plot(future_dates, preds, marker='x', linestyle='--', label='Forward Predictive Trend')
plt.title('Unified Sales Baseline & Forward Projections')
plt.legend()
plt.savefig('sales_forecast.png')
plt.close()
