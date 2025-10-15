import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

data=pd.read_csv("IRIS.csv")

sns.countplot(x='sepal_length', data=data)
plt.title("Sepal length Distribution")
plt.show()

sns.countplot(x='sepal_width',data=data)
plt.title('Sepal width Distribution')
plt.show()
    
sns.countplot(x='petal_length',data=data)
plt.title("Petal length Distribution")
plt.show()

sns.countplot(x='petal_width',data=data)
plt.title("Petal width Distribution")
plt.show()

sns.countplot(x='species',data=data)
plt.title("Species Distribution")
plt.show()

sns.heatmap(data[['sepal_length','sepal_width']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title("Sepal Heatmap")
plt.show()

sns.heatmap(data[['petal_length','petal_width']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title("Petal Heatmap")
plt.show()

# ----- Original vs Scaled scatter for Iris features -----

# Choose two numeric Iris features to compare
feat_x = "petal_length"   # change if IRIS.csv uses different header variants
feat_y = "petal_width"

# Filter rows where both selected features are present and numeric
data = data.dropna(subset=[feat_x, feat_y]).copy()
data[feat_x] = pd.to_numeric(data[feat_x], errors="coerce")
data[feat_y] = pd.to_numeric(data[feat_y], errors="coerce")
data = data.dropna(subset=[feat_x, feat_y])

# Scale the two features with StandardScaler
pipe = Pipeline([("scaler", StandardScaler())])  # z = (x - mean) / std [13]
scaled = pipe.fit_transform(data[[feat_x, feat_y]])
data_scaled = pd.DataFrame(scaled, columns=["Scaled X", "Scaled Y"], index=data.index)

# Create one figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))  # [19]
ax1, ax2 = axes

# Left subplot: original values; color by species if available
if "species" in data.columns:
    species = data["species"].astype(str)
    for s in species.unique():
        m = species == s
        ax1.scatter(data.loc[m, feat_x], data.loc[m, feat_y], s=25, label=s)
    ax1.legend(title="species")  # legend for categories [15]
else:
    ax1.scatter(data[feat_x], data[feat_y], s=25)
ax1.set_title(f"Original: {feat_x} vs {feat_y}")
ax1.set_xlabel(feat_x)
ax1.set_ylabel(feat_y)

# Right subplot: scaled values; same coloring masks
if "species" in data.columns:
    species = data["species"].astype(str)
    for s in species.unique():
        m = species == s
        ax2.scatter(data_scaled.loc[m, "Scaled X"], data_scaled.loc[m, "Scaled Y"], s=25, label=s)
    ax2.legend(title="species")
else:
    ax2.scatter(data_scaled["Scaled X"], data_scaled["Scaled Y"], s=25)
ax2.set_title("Processed: Scaled features")
ax2.set_xlabel("Scaled X")
ax2.set_ylabel("Scaled Y")

fig.tight_layout()
plt.show()
