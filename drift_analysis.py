import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score
from scipy.stats import ks_2samp
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  MLOps CONCEPT DRIFT: ADAPTIVE FRAUD SIMULATION")
print("=" * 65)

# =============================================================================
# 1. LOAD DATA & PREPROCESS
# =============================================================================
print("\n>> 1. Loading data...")
df = pd.read_csv('DataSet_clean.csv')

LABEL_COL = 'F3910'
CAT_COLS = ['F2230', 'F3886', 'F3888', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']

y = df[LABEL_COL].fillna(0).astype(int)

drop_cols = CAT_COLS + [LABEL_COL, 'Unnamed: 0']
X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
X_raw = X_raw.select_dtypes(include=[np.number])

var_mask = X_raw.var() > 0
X_raw = X_raw.loc[:, var_mask]
X_filled = X_raw.fillna(X_raw.median())
feature_names = X_filled.columns.tolist()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filled)

# Split into Train and "Original Test"
X_train, X_test_orig, y_train, y_test = train_test_split(
    X_scaled, y.values, test_size=0.3, random_state=42, stratify=y.values
)

print(f"  Train: {X_train.shape} | Test: {X_test_orig.shape}")

# =============================================================================
# 2. TRAIN BASELINE MODEL & EVALUATE
# =============================================================================
print("\n>> 2. Training Baseline XGBoost Model...")
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
clf = xgb.XGBClassifier(
    n_estimators=200, 
    max_depth=5, 
    learning_rate=0.05, 
    scale_pos_weight=scale_pos_weight,
    eval_metric='auc',
    random_state=42,
    use_label_encoder=False
)
clf.fit(X_train, y_train)

# Original Performance
probs_orig = clf.predict_proba(X_test_orig)[:, 1]
preds_orig = (probs_orig > 0.5).astype(int)

auc_orig = roc_auc_score(y_test, probs_orig)
rec_orig = recall_score(y_test, preds_orig)
f1_orig  = f1_score(y_test, preds_orig)

print(f"  Baseline (Original) Performance:")
print(f"  AUC: {auc_orig:.4f} | Recall: {rec_orig:.4f} | F1: {f1_orig:.4f}")

# Extract Top Features for Simulation
importances = clf.feature_importances_
top_indices = np.argsort(importances)[::-1][:20]
top_features = [feature_names[i] for i in top_indices]
print(f"  Top 5 Baseline Features: {top_features[:5]}")

# =============================================================================
# 3. SIMULATE CONCEPT DRIFT (ADAPTIVE FRAUD)
# =============================================================================
print("\n>> 3. Simulating Concept Drift on Test Set...")
# We create a drifted test set where mules "adapt" to look legitimate
X_test_drifted = X_test_orig.copy()

mule_mask_test = y_test == 1
legit_mask_test = y_test == 0

# For the top 15 most important features, mules shift 60% towards the legitimate median
SHIFT_RATIO = 0.60

legit_medians = np.median(X_test_orig[legit_mask_test], axis=0)

for idx in top_indices[:15]:
    mule_vals = X_test_drifted[mule_mask_test, idx]
    legit_med = legit_medians[idx]
    
    # Shift towards legitimate median
    shift_amount = (legit_med - mule_vals) * SHIFT_RATIO
    
    # Add small random noise to simulate natural variance
    noise = np.random.normal(0, 0.1 * np.std(mule_vals), size=len(mule_vals))
    
    X_test_drifted[mule_mask_test, idx] = mule_vals + shift_amount + noise

# =============================================================================
# 4. STATISTICAL DRIFT MEASUREMENT (KS TESTS)
# =============================================================================
print("\n>> 4. Running KS Tests for Feature Drift...")
ks_stats = []
p_values = []

for i in range(X_test_orig.shape[1]):
    # Compare feature distribution between Original Test and Drifted Test
    stat, p = ks_2samp(X_test_orig[:, i], X_test_drifted[:, i])
    ks_stats.append(stat)
    p_values.append(p)

# We are only interested in features that drifted
ks_results = pd.DataFrame({
    'Feature': feature_names,
    'KS_Statistic': ks_stats,
    'P_Value': p_values
})
ks_results = ks_results.sort_values(by='KS_Statistic', ascending=False)

print("  Top 5 Drifted Features:")
for _, row in ks_results.head(5).iterrows():
    print(f"  {row['Feature']:<10} KS={row['KS_Statistic']:.4f} (p={row['P_Value']:.4e})")

# =============================================================================
# 5. EVALUATE IMPACT ON PERFORMANCE
# =============================================================================
print("\n>> 5. Evaluating Model Decay...")
probs_drifted = clf.predict_proba(X_test_drifted)[:, 1]
preds_drifted = (probs_drifted > 0.5).astype(int)

auc_drifted = roc_auc_score(y_test, probs_drifted)
rec_drifted = recall_score(y_test, preds_drifted)
f1_drifted  = f1_score(y_test, preds_drifted)

print(f"  Drifted Performance:")
print(f"  AUC: {auc_drifted:.4f} | Recall: {rec_drifted:.4f} | F1: {f1_drifted:.4f}")

auc_drop = (auc_orig - auc_drifted) / auc_orig * 100
rec_drop = (rec_orig - rec_drifted) / rec_orig * 100
print(f"  Performance Drop: AUC -{auc_drop:.1f}% | Recall -{rec_drop:.1f}%")

# =============================================================================
# 6. VISUALIZATIONS
# =============================================================================
print("\n>> 6. Generating Visualizations...")
DARK_BG   = 'white'
CARD_BG   = 'white'
TEXT_CLR  = 'black'
MULE_C    = '#f43f5e'
LEGIT_C   = '#38bdf8'
plt.style.use('default')
sns.set_style('whitegrid')

# A. Drift Dashboard (Performance Drop Summary)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=DARK_BG)
ax1.set_facecolor(CARD_BG)
ax2.set_facecolor(CARD_BG)

metrics_auc = [auc_orig, auc_drifted]
metrics_rec = [rec_orig, rec_drifted]
labels = ['Original Data', 'Drifted Data\n(Adaptive Fraud)']

ax1.bar(labels, metrics_auc, color=['#38bdf8', '#f43f5e'], width=0.5)
ax1.set_title('Detection Power Decay (AUC)', color=TEXT_CLR)
ax1.set_ylim(0, 1.0)
for i, v in enumerate(metrics_auc):
    ax1.text(i, v - 0.1, f"{v:.3f}", ha='center', color='white', fontweight='bold', fontsize=12)

ax2.bar(labels, metrics_rec, color=['#38bdf8', '#f43f5e'], width=0.5)
ax2.set_title('Fraud Capture Decay (Recall)', color=TEXT_CLR)
ax2.set_ylim(0, 1.0)
for i, v in enumerate(metrics_rec):
    ax2.text(i, v - 0.1, f"{v:.3f}", ha='center', color='white', fontweight='bold', fontsize=12)

fig.suptitle('MLOps Dashboard: Model Decay due to Adaptive Fraud', color=TEXT_CLR, fontsize=16)
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/drift_dashboard.png', dpi=150)
plt.close()

# B. Feature Drift Ranking (KS Statistics)
top_drift = ks_results.head(15)
plt.figure(figsize=(10, 6), facecolor=DARK_BG)
ax = plt.gca()
ax.set_facecolor(CARD_BG)

sns.barplot(x='KS_Statistic', y='Feature', data=top_drift, palette='rocket', ax=ax)
ax.set_title('Top 15 Drifted Features (KS Test Statistic)', color=TEXT_CLR)
ax.set_xlabel('Kolmogorov-Smirnov Statistic (Magnitude of Drift)', color=TEXT_CLR)
ax.set_ylabel('Feature', color=TEXT_CLR)
ax.tick_params(colors=TEXT_CLR)
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/feature_drift_ranking.png', dpi=150)
plt.close()

# C. Before vs After Distributions (KDE for top 3 drifted features)
fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=DARK_BG)
top_3_features = top_drift['Feature'].tolist()[:3]

for i, feat in enumerate(top_3_features):
    ax = axes[i]
    ax.set_facecolor(CARD_BG)
    f_idx = feature_names.index(feat)
    
    # We plot the mule distribution Before and After
    sns.kdeplot(X_test_orig[mule_mask_test, f_idx], ax=ax, color=LEGIT_C, fill=True, label='Mules (Original)')
    sns.kdeplot(X_test_drifted[mule_mask_test, f_idx], ax=ax, color=MULE_C, fill=True, label='Mules (Drifted)')
    
    # Also plot the legit distribution as a reference
    sns.kdeplot(X_test_orig[legit_mask_test, f_idx], ax=ax, color='black', linestyle='--', label='Legit Baseline')
    
    ax.set_title(f'Feature: {feat}', color=TEXT_CLR)
    ax.set_xlabel('Standardized Value', color=TEXT_CLR)
    ax.tick_params(colors=TEXT_CLR)
    if i == 0:
        ax.legend()
    else:
        ax.legend().remove()

fig.suptitle('Before vs After: Mules adapting to mimic Legitimate Baseline', color=TEXT_CLR, fontsize=15)
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/before_after_distributions.png', dpi=150)
plt.close()

print("\n>> DONE. Outputs saved successfully.")
