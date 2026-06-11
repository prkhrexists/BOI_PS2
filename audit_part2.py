"""
PLEXUS — Label Hunter + Feature Reducer
Run this after dataset_audit.py
"""

import pandas as pd
import numpy as np

print("Loading dataset...")
df = pd.read_csv("DataSet.csv")
print(f"Loaded: {df.shape}")

# ── 1. DROP ALL-NULL COLUMNS ─────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1: DROP EMPTY COLUMNS")
print("="*60)

before = df.shape[1]
df_clean = df.dropna(axis=1, how='all')
after = df_clean.shape[1]
print(f"  Dropped {before - after} fully-null columns")
print(f"  Remaining: {after} columns")

# ── 2. FIND LIKELY LABEL COLUMN ──────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2: HUNT FOR LABEL COLUMN")
print("="*60)

# Look for binary columns (0/1 or True/False)
binary_cols = []
for col in df_clean.columns:
    unique_vals = df_clean[col].dropna().unique()
    if len(unique_vals) == 2:
        vals = set(unique_vals)
        if vals in [{0, 1}, {0.0, 1.0}, {'0', '1'}, {True, False}, {'True', 'False'}]:
            count_1 = (df_clean[col] == 1).sum() + (df_clean[col] == 1.0).sum()
            pct_1 = count_1 / len(df_clean) * 100
            binary_cols.append((col, count_1, pct_1))

print(f"\n  Found {len(binary_cols)} binary (0/1) columns:")
print(f"  {'Column':<12} {'Count of 1s':<15} {'% of 1s':<10}")
print(f"  {'-'*40}")
for col, cnt, pct in sorted(binary_cols, key=lambda x: x[2]):
    marker = " ← LIKELY LABEL (rare positive class)" if 1 < pct < 30 else ""
    print(f"  {col:<12} {cnt:<15} {pct:.2f}%{marker}")

# ── 3. MOST LIKELY LABEL ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3: TOP LABEL CANDIDATES (1-30% positive rate)")
print("="*60)

candidates = [(col, cnt, pct) for col, cnt, pct in binary_cols if 1 < pct < 30]
if candidates:
    for col, cnt, pct in candidates:
        print(f"  Column '{col}': {cnt} positives ({pct:.2f}%)")
else:
    print("  No binary columns with 1-30% positive rate found.")
    print("  Checking for columns with very few unique values...")
    for col in df_clean.columns:
        u = df_clean[col].nunique()
        if u <= 5 and u > 1:
            print(f"  '{col}': {df_clean[col].value_counts().to_dict()}")

# ── 4. MEANINGFUL FEATURE SUMMARY ────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 4: MEANINGFUL FEATURES (non-null, non-constant)")
print("="*60)

# Drop low-variance (near-constant) columns
from sklearn.feature_selection import VarianceThreshold
try:
    numeric_df = df_clean.select_dtypes(include=[np.number]).fillna(0)
    selector = VarianceThreshold(threshold=0.01)
    selector.fit(numeric_df)
    high_var_cols = numeric_df.columns[selector.get_support()].tolist()
    print(f"  High-variance numeric columns: {len(high_var_cols)}")
    print(f"  Sample: {high_var_cols[:10]}")
except Exception as e:
    print(f"  Variance filter error: {e}")

# ── 5. DATETIME COLUMN EXPLORE ────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5: DATETIME COLUMN (F3888)")
print("="*60)

if 'F3888' in df_clean.columns:
    print(f"  Sample values: {df_clean['F3888'].dropna().head(10).tolist()}")
    print(f"  Unique count: {df_clean['F3888'].nunique()}")
    print(f"  Null count: {df_clean['F3888'].isnull().sum()}")

# ── 6. CATEGORICAL COLUMNS ───────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 6: CATEGORICAL COLUMNS")
print("="*60)

cat_cols = ['F2230', 'F3886', 'F3888', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']
for col in cat_cols:
    if col in df_clean.columns:
        print(f"\n  '{col}':")
        print(f"    Unique values ({df_clean[col].nunique()}): {df_clean[col].value_counts().head(5).to_dict()}")

# ── 7. SAVE CLEAN DATASET ────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7: SAVE CLEAN DATASET")
print("="*60)

df_clean.to_csv("DataSet_clean.csv", index=False)
print(f"  Saved DataSet_clean.csv — {df_clean.shape[0]} rows x {df_clean.shape[1]} cols")

print("\n✅ Done. Paste output to Claude.")
