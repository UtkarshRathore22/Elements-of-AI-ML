import pandas as pd

# Load raw dump
df = pd.read_csv("intel_all_skus_2010_2025.csv", header=None)

# Step 1: Drop completely empty columns
df = df.dropna(axis=1, how="all")

# Step 2: Forward-fill family/model if missing
df[0] = df[0].ffill()

# Step 3: Rename columns (pick the ones we care about)
# WARNING: adjust indices depending on how your CSV looks after cleaning
df = df.rename(columns={
    0: "Family",
    1: "Model",
    2: "Cores",
    3: "Threads",
    4: "Base_Clock",
    5: "Boost_Clock",
    6: "L3_Cache",
    7: "TDP",
    8: "Release_Date",
    9: "Price"
})

# Step 4: Keep only useful columns
keep_cols = ["Family","Model","Cores","Threads","Base_Clock","Boost_Clock","L3_Cache","TDP","Release_Date","Price"]
df = df[keep_cols]

# Step 5: Drop duplicates & reset index
df = df.drop_duplicates().reset_index(drop=True)

# Save clean version
df.to_csv("intel_cleaned_skus.csv", index=False, encoding="utf-8")

print(f"✅ Cleaned dataset saved with {len(df)} rows")
