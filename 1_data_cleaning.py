# ============================================================
# DATA CLEANING - Real Estate Investment Advisor
# ============================================================

import pandas as pd
import numpy as np

# ── 1. Load Data ──────────────────────────────────────────────
df = pd.read_csv('india_housing_prices.csv')
print(f"✅ Data Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Missing Values Check ───────────────────────────────────
print("\n📋 Missing Values:")
print(df.isnull().sum())
# No missing values in this dataset

# ── 3. Duplicate Rows Remove ──────────────────────────────────
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"\n🧹 Duplicates Removed: {before - after} rows removed")
print(f"   Remaining rows: {after}")

# ── 4. Remove Unnecessary Column ─────────────────────────────
df.drop(columns=['ID'], inplace=True)
print("\n🗑️  Dropped column: ID (not useful for ML)")

# ── 5. Fix Data Types ─────────────────────────────────────────
df['BHK'] = df['BHK'].astype(int)
df['Size_in_SqFt'] = df['Size_in_SqFt'].astype(int)
df['Year_Built'] = df['Year_Built'].astype(int)
print("\n🔧 Data types fixed (BHK, Size, Year_Built → int)")

# ── 6. Outlier Removal using IQR ─────────────────────────────
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(df)
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    after = len(df)
    print(f"   {column}: {before - after} outliers removed")
    return df

print("\n📊 Outlier Removal (IQR method):")
df = remove_outliers(df, 'Price_in_Lakhs')
df = remove_outliers(df, 'Size_in_SqFt')
df = remove_outliers(df, 'Price_per_SqFt')

# ── 7. Text Cleaning (strip whitespace) ───────────────────────
str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].str.strip()
print(f"\n✅ Whitespace cleaned in {len(str_cols)} text columns")

# ── 8. Final Summary ──────────────────────────────────────────
print(f"\n✅ CLEANING COMPLETE!")
print(f"   Final Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\n📋 Final Column List:")
for col in df.columns:
    print(f"   - {col} ({df[col].dtype})")

# ── 9. Save Cleaned Data ──────────────────────────────────────
df.to_csv('cleaned_data.csv', index=False)
print(f"\n💾 Saved: cleaned_data.csv")
