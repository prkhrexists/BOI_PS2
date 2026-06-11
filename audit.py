import pandas as pd
import numpy as np
import os
import glob

# ── 1. FIND YOUR FILES ──────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: FILES FOUND")
print("=" * 60)

# Change this path to wherever your dataset folder is
DATASET_PATH = "."  # current folder, change if needed

files = glob.glob(os.path.join(DATASET_PATH, "**/*"), recursive=True)
data_files = [f for f in files if f.endswith(('.csv', '.xlsx', '.json', '.parquet'))]

for f in data_files:
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"  {f}  ({size_mb:.2f} MB)")

# ── 2. LOAD & BASIC SHAPE ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: SHAPE & COLUMNS")
print("=" * 60)

dfs = {}
for f in data_files:
    try:
        if f.endswith('.csv'):
            df = pd.read_csv(f)
        elif f.endswith('.xlsx'):
            df = pd.read_excel(f)
        elif f.endswith('.json'):
            df = pd.read_json(f)
        dfs[f] = df
        print(f"\n📄 {os.path.basename(f)}")
        print(f"   Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
        print(f"   Columns: {list(df.columns)}")
    except Exception as e:
        print(f"   ❌ Could not load {f}: {e}")

# ── 3. LABEL ANALYSIS ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: LABEL / TARGET COLUMN")
print("=" * 60)

label_keywords = ['label', 'fraud', 'mule', 'flag', 'target', 'is_fraud', 'class']

for fname, df in dfs.items():
    print(f"\n📄 {os.path.basename(fname)}")
    found = False
    for col in df.columns:
        if any(kw in col.lower() for kw in label_keywords):
            print(f"   🎯 Likely label column: '{col}'")
            print(f"      Value counts:\n{df[col].value_counts().to_string()}")
            pct = df[col].value_counts(normalize=True) * 100
            print(f"      Class balance: {pct.to_string()}")
            found = True
    if not found:
        print("   ⚠️  No obvious label column found — list all unique-value-low columns:")
        for col in df.columns:
            if df[col].nunique() <= 5:
                print(f"      '{col}': {df[col].unique()}")

# ── 4. FEATURE TYPES ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: FEATURE TYPE BREAKDOWN")
print("=" * 60)

for fname, df in dfs.items():
    print(f"\n📄 {os.path.basename(fname)}")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()

    # Check string columns that look like dates
    for col in categorical_cols:
        sample = df[col].dropna().head(5).tolist()
        if any(str(s).count('-') >= 2 or str(s).count('/') >= 2 for s in sample):
            datetime_cols.append(col)

    print(f"   Numeric features  : {len(numeric_cols)}  → {numeric_cols[:8]}{'...' if len(numeric_cols) > 8 else ''}")
    print(f"   Categorical features: {len(categorical_cols)}  → {categorical_cols[:8]}{'...' if len(categorical_cols) > 8 else ''}")
    print(f"   Datetime-like cols  : {len(datetime_cols)}  → {datetime_cols}")

# ── 5. MISSING DATA ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: MISSING DATA")
print("=" * 60)

for fname, df in dfs.items():
    print(f"\n📄 {os.path.basename(fname)}")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        print("   ✅ No missing values")
    else:
        print(f"   ⚠️  {len(missing)} columns have missing values:")
        print(missing.head(10).to_string())

# ── 6. TRANSACTION DETECTION ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: TRANSACTION / TIME-SERIES SIGNALS")
print("=" * 60)

tx_keywords = ['amount', 'txn', 'transaction', 'transfer', 'credit', 'debit',
               'timestamp', 'date', 'time', 'balance', 'sender', 'receiver',
               'beneficiary', 'remitter', 'upi', 'ifsc']

for fname, df in dfs.items():
    print(f"\n📄 {os.path.basename(fname)}")
    tx_cols = [col for col in df.columns if any(kw in col.lower() for kw in tx_keywords)]
    if tx_cols:
        print(f"   💳 Transaction-like columns found: {tx_cols}")
    else:
        print(f"   📋 Looks like static/account-level features only (no transaction columns)")

# ── 7. ACCOUNT ID / LINKAGE ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: ACCOUNT / ID COLUMNS (for graph linking)")
print("=" * 60)

id_keywords = ['id', 'account', 'acc', 'customer', 'cust', 'phone', 'mobile',
               'device', 'ip', 'email', 'pan', 'aadhaar', 'ifsc']

for fname, df in dfs.items():
    print(f"\n📄 {os.path.basename(fname)}")
    id_cols = [col for col in df.columns if any(kw in col.lower() for kw in id_keywords)]
    if id_cols:
        print(f"   🔗 ID/linkage columns: {id_cols}")
        for col in id_cols[:3]:
            print(f"      '{col}' — {df[col].nunique():,} unique values, sample: {df[col].dropna().head(3).tolist()}")

# ── 8. QUICK SUMMARY FOR CLAUDE ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY — PASTE THIS TO CLAUDE")
print("=" * 60)

for fname, df in dfs.items():
    print(f"\nFile: {os.path.basename(fname)}")
    print(f"  Rows x Cols: {df.shape}")
    label_col = next((c for c in df.columns if any(k in c.lower() for k in label_keywords)), "NOT FOUND")
    print(f"  Label column: {label_col}")
    tx_present = any(any(kw in col.lower() for kw in tx_keywords) for col in df.columns)
    print(f"  Transaction data: {'YES' if tx_present else 'NO — static features only'}")
    ts_present = len(df.select_dtypes(include=['datetime']).columns) > 0
    print(f"  Timestamps present: {'YES' if ts_present else 'NO'}")
    print(f"  Numeric cols: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"  Categorical cols: {len(df.select_dtypes(include=['object']).columns)}")

print("\n✅ Audit complete. Paste the output above to Claude.")
