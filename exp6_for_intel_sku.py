# exp7.0.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load CSV
df = pd.read_csv("intel_cleaned_skus.csv")

# Show available columns
print("Columns in CSV:")
print(df.columns.tolist())

# --- Helper: convert clock values into GHz ---
def to_ghz(value):
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        # handle formats like "3.7", "3.7 ghz", "3700 mhz"
        if "mhz" in value:
            try:
                return float(value.replace("mhz", "").strip()) / 1000
            except:
                return None
        elif "ghz" in value:
            try:
                return float(value.replace("ghz", "").strip())
            except:
                return None
        else:
            try:
                return float(value)
            except:
                return None
    elif isinstance(value, (int, float)):
        return float(value)
    return None

# --- Convert clock columns ---
base_col = "Base_Clock"
boost_col = "Boost_Clock"

df["Base Clock (GHz)"] = df[base_col].apply(to_ghz)
df["Boost Clock (GHz)"] = df[boost_col].apply(to_ghz)

# --- Drop rows with missing values ---
df = df.dropna(subset=["Base Clock (GHz)", "Boost Clock (GHz)"])

# --- Scale values ---
pipeline = Pipeline([
    ('scaler', StandardScaler())
])

scaled = pipeline.fit_transform(df[["Base Clock (GHz)", "Boost Clock (GHz)"]])

df_scaled = pd.DataFrame(
    scaled,
    columns=["Scaled Base Clock", "Scaled Boost Clock"]
)

# --- Plot original vs processed ---
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(df["Base Clock (GHz)"], df["Boost Clock (GHz)"], color="blue", alpha=0.6)
plt.title("Original: Base Clock vs Boost Clock")
plt.xlabel("Base Clock (GHz)")
plt.ylabel("Boost Clock (GHz)")

plt.subplot(1, 2, 2)
plt.scatter(df_scaled["Scaled Base Clock"], df_scaled["Scaled Boost Clock"], color="orange", alpha=0.6)
plt.title("Processed: Base Clock vs Boost Clock (Scaled)")
plt.xlabel("Scaled Base Clock")
plt.ylabel("Scaled Boost Clock")

plt.tight_layout()
plt.show()
