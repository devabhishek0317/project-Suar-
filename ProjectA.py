import io
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_DIR / ".runtime"
MPL_CONFIG_DIR = RUNTIME_DIR / "matplotlib"
XDG_CACHE_DIR = RUNTIME_DIR / "cache"

MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
XDG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Keep Matplotlib and font caches inside the project so the script
# works reliably even when the home directory is not writable.
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. Embedded mock dataset for instant execution
csv_data = """name,class,score,age
Alice,A,85,15
Bob,B,72,16
Charlie,A,,15
David,B,90,16
Eva,A,78,14
Frank,B,,15
Grace,A,95,16
"""
df = pd.read_csv(io.StringIO(csv_data))

print("--- Initial Data View ---")
print(df.head())

# 2. Clean: Impute missing numerical metrics with column means safely
num_cols = df.select_dtypes(include='number').columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

print("\n--- Summary Statistics (Post-Cleaning) ---")
print(df.describe())

# 3. Visualization 1: Distribution Profile
plt.figure(figsize=(6, 4))
sns.histplot(df['score'], kde=True)
plt.title('Score Distribution Profile')
plt.tight_layout()
plt.savefig(PROJECT_DIR / 'score_hist.png')
plt.close()

# 4. Visualization 2: Categorical Comparison Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(x='class', y='score', data=df)
plt.title('Performance Metrics by Class')
plt.tight_layout()
plt.savefig(PROJECT_DIR / 'score_box.png')
plt.close()

# 5. Visualization 3: Numeric Correlation Heatmap
plt.figure(figsize=(5, 4))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig(PROJECT_DIR / 'corr_heatmap.png')
plt.close()

print(f"\nProcessing complete! Evaluation plots (.png) saved to: {PROJECT_DIR}")
