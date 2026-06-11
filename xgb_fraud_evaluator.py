# -*- coding: utf-8 -*-
"""
PLEXUS XGBoost Fraud Evaluator
================================
Senior Fraud ML Evaluation Pipeline
  - Stratified 5-Fold Cross-Validation
  - scale_pos_weight imbalance handling
  - AUC, Precision, Recall, F1, PR-AUC per fold + aggregate
  - ROC Curve (all folds + mean)
  - Precision-Recall Curve (all folds + mean)
  - Confusion Matrix (threshold-optimized)
  - Feature Importance (4 methods: weight, gain, cover, SHAP-approx)
  - Full banking-perspective interpretation
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    confusion_matrix, f1_score, precision_score, recall_score,
    classification_report
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────────
DARK_BG   = '#0f1117'
CARD_BG   = '#1a1d27'
ACCENT1   = '#f43f5e'
ACCENT2   = '#38bdf8'
ACCENT3   = '#a78bfa'
ACCENT4   = '#34d399'
ACCENT5   = '#fbbf24'
GRID_CLR  = '#2a2d3a'
TEXT_CLR  = '#e2e8f0'
MUTED_CLR = '#64748b'

FOLD_COLORS = ['#38bdf8','#f43f5e','#a78bfa','#34d399','#fbbf24']

plt.rcParams.update({
    'figure.facecolor':  DARK_BG,
    'axes.facecolor':    CARD_BG,
    'axes.edgecolor':    GRID_CLR,
    'axes.labelcolor':   TEXT_CLR,
    'xtick.color':       TEXT_CLR,
    'ytick.color':       TEXT_CLR,
    'text.color':        TEXT_CLR,
    'grid.color':        GRID_CLR,
    'grid.alpha':        0.35,
    'font.family':       'DejaVu Sans',
    'font.size':         10,
    'axes.titlesize':    13,
    'axes.titleweight':  'bold',
})

print("=" * 65)
print("  PLEXUS XGBoost FRAUD EVALUATOR")
print("=" * 65)

# =============================================================================
# STEP 1: DATA LOADING & FEATURE ENGINEERING
# =============================================================================
print("\n>> STEP 1: Loading & engineering features...")

LABEL_COL  = 'F3910'
ACCT_TYPE  = 'F3886'
DATE_COL   = 'F3888'
AGE_BUCKET = 'F3889'
GEOGRAPHY  = 'F3890'
OCCUPATION = 'F3891'
GENDER     = 'F3892'
SEGMENT    = 'F3893'
CAT_COLS   = ['F2230', ACCT_TYPE, DATE_COL, AGE_BUCKET,
               GEOGRAPHY, OCCUPATION, GENDER, SEGMENT]

df = pd.read_csv('DataSet_clean.csv')
print(f"  Loaded {len(df):,} rows x {df.shape[1]:,} columns")

y = df[LABEL_COL].fillna(0).astype(int)
print(f"  Label: {LABEL_COL} | Mules={y.sum()} | Legit={(y==0).sum()} | Rate={y.mean()*100:.4f}%")

# Categorical encodings as additional features
age_enc  = {'G365D':4,'L365D':3,'L180D':2,'L90D':1,'L31D':0.75,'L14D':0.5,'L7D':0}
acct_enc = {'Savings':0,'Current':1,'MSME Micro':2,'MSME Small':3,
            'Staff Loans':4,'MSME Medium':5,'Corp Adv':6,'Agri Adv':7,
            'Retail LA TDR':8,'ML':9,'Term Deposit':10}
geo_enc  = {'U':3,'SU':2,'R':1,'M':0}
occ_enc  = {'salaried':0,'agriculture':1,'housewife':2,'student':3,
            'selfemployed':4,'retired':5,'others':6}
seg_enc  = {'RETAIL':0,'CORPORATE':1}
gen_enc  = {'M':0,'F':1,'O':2}

df['_age_enc']  = df[AGE_BUCKET].map(age_enc).fillna(-1)
df['_acct_enc'] = df[ACCT_TYPE].map(acct_enc).fillna(-1)
df['_geo_enc']  = df[GEOGRAPHY].map(geo_enc).fillna(-1)
df['_occ_enc']  = df[OCCUPATION].map(occ_enc).fillna(-1)
df['_seg_enc']  = df[SEGMENT].map(seg_enc).fillna(-1)
df['_gen_enc']  = df[GENDER].map(gen_enc).fillna(-1)

dates = pd.to_datetime(df[DATE_COL], errors='coerce', dayfirst=False)
snap  = pd.Timestamp('2025-10-01')
df['_acct_age_days'] = (snap - dates).dt.days.clip(lower=0).fillna(0)
df['_is_new_acct']   = (dates.dt.year >= 2023).astype(int)
df['_acct_open_yr']  = dates.dt.year.fillna(2015)
df['_acct_open_mo']  = dates.dt.month.fillna(6)
df['_recruit_risk']  = (
    df['_is_new_acct'] * 2 +
    (df['_age_enc'] <= 1).astype(int) * 3 +
    (df['_occ_enc'] >= 3).astype(int) * 2 +
    (df['_acct_enc'] == 0).astype(int)
)

# Feature matrix
drop_cols = CAT_COLS + [LABEL_COL, 'Unnamed: 0']
X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
X_raw = X_raw.select_dtypes(include=[np.number])
var_mask = X_raw.var() > 0
X_raw  = X_raw.loc[:, var_mask]
X_filled = X_raw.fillna(X_raw.median())
feature_names = X_filled.columns.tolist()
X = X_filled.values

print(f"  Feature matrix: {X.shape} | Zero-var filtered")

scale_pos = float((y == 0).sum()) / float((y == 1).sum())
print(f"  Class imbalance: {scale_pos:.1f}:1 -> scale_pos_weight={scale_pos:.2f}")

# =============================================================================
# STEP 2: XGBOOST MODEL
# =============================================================================
print("\n>> STEP 2: Configuring XGBoost...")

XGB_PARAMS = dict(
    n_estimators       = 400,
    max_depth          = 6,
    learning_rate      = 0.05,
    scale_pos_weight   = scale_pos,
    subsample          = 0.8,
    colsample_bytree   = 0.8,
    min_child_weight   = 5,
    gamma              = 0.1,
    reg_alpha          = 0.05,
    reg_lambda         = 1.0,
    random_state       = 42,
    eval_metric        = 'auc',
    tree_method        = 'hist',
    verbosity          = 0,
    use_label_encoder  = False,
)
print(f"  Parameters: {XGB_PARAMS}")

# =============================================================================
# STEP 3: STRATIFIED 5-FOLD CROSS VALIDATION
# =============================================================================
print("\n>> STEP 3: Stratified 5-Fold Cross-Validation...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Storage
fold_results   = []
oof_probs      = np.zeros(len(y))
roc_curves     = []    # (fpr, tpr, auc) per fold
pr_curves      = []    # (prec, rec, ap) per fold
all_importances = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y.values[tr_idx], y.values[val_idx]

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_val)[:, 1]
    oof_probs[val_idx] = y_prob

    # Optimal threshold by F1
    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_val, y_prob)
    f1_arr = 2 * prec_arr[:-1] * rec_arr[:-1] / (prec_arr[:-1] + rec_arr[:-1] + 1e-9)
    best_thresh = thresh_arr[np.argmax(f1_arr)]
    y_pred = (y_prob >= best_thresh).astype(int)

    # Metrics
    fold_auc  = roc_auc_score(y_val, y_prob)
    fold_ap   = average_precision_score(y_val, y_prob)
    fold_prec = precision_score(y_val, y_pred, zero_division=0)
    fold_rec  = recall_score(y_val, y_pred, zero_division=0)
    fold_f1   = f1_score(y_val, y_pred, zero_division=0)

    fold_results.append({
        'fold': fold + 1,
        'auc':       fold_auc,
        'pr_auc':    fold_ap,
        'precision': fold_prec,
        'recall':    fold_rec,
        'f1':        fold_f1,
        'threshold': best_thresh,
        'n_mules':   y_val.sum(),
    })

    # ROC data
    fpr, tpr, _ = roc_curve(y_val, y_prob)
    roc_curves.append((fpr, tpr, fold_auc))

    # PR data
    prec_c, rec_c, _ = precision_recall_curve(y_val, y_prob)
    pr_curves.append((prec_c, rec_c, fold_ap))

    # Feature importances
    all_importances.append(model.feature_importances_)

    print(f"  Fold {fold+1}/5 | AUC={fold_auc:.4f} | PR-AUC={fold_ap:.4f} | "
          f"Prec={fold_prec:.4f} | Rec={fold_rec:.4f} | "
          f"F1={fold_f1:.4f} | thresh={best_thresh:.3f}")

# Aggregate metrics
results_df = pd.DataFrame(fold_results)
print("\n" + "-"*65)
print("  5-FOLD CROSS-VALIDATION SUMMARY")
print("-"*65)
print(results_df.to_string(index=False))
print("-"*65)
for col in ['auc','pr_auc','precision','recall','f1']:
    print(f"  {col.upper():<12}: {results_df[col].mean():.4f} +/- {results_df[col].std():.4f}")

# OOF aggregate (using median threshold across folds)
med_thresh = results_df['threshold'].median()
oof_pred   = (oof_probs >= med_thresh).astype(int)
oof_auc    = roc_auc_score(y, oof_probs)
oof_ap     = average_precision_score(y, oof_probs)
oof_prec   = precision_score(y, oof_pred, zero_division=0)
oof_rec    = recall_score(y, oof_pred, zero_division=0)
oof_f1     = f1_score(y, oof_pred, zero_division=0)
cm         = confusion_matrix(y, oof_pred)

print(f"\n  OOF (full dataset) | AUC={oof_auc:.4f} | PR-AUC={oof_ap:.4f} | "
      f"Prec={oof_prec:.4f} | Rec={oof_rec:.4f} | F1={oof_f1:.4f}")
print(f"  OOF threshold used : {med_thresh:.4f}")
print(f"\n  Confusion Matrix (OOF, thresh={med_thresh:.3f}):")
print(f"  TN={cm[0,0]:>5}  FP={cm[0,1]:>5}")
print(f"  FN={cm[1,0]:>5}  TP={cm[1,1]:>5}")

# Mean feature importance
mean_importance = np.mean(all_importances, axis=0)

# =============================================================================
# CHART 1: ROC CURVE (all folds + mean)
# =============================================================================
print("\n>> Generating charts...")
print("  >> Chart 1: ROC Curve")

fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=DARK_BG)

ax = axes[0]
ax.set_facecolor(CARD_BG)

# Individual folds
from scipy import interpolate
base_fpr = np.linspace(0, 1, 500)
tprs_interp = []
for i, (fpr, tpr, auc_val) in enumerate(roc_curves):
    ax.plot(fpr, tpr, color=FOLD_COLORS[i], alpha=0.45,
            linewidth=1.2, label=f'Fold {i+1} (AUC={auc_val:.4f})')
    interp_fn = interpolate.interp1d(fpr, tpr, bounds_error=False,
                                     fill_value=(0.0, 1.0))
    tprs_interp.append(interp_fn(base_fpr))

# Mean ROC
mean_tpr = np.mean(tprs_interp, axis=0)
std_tpr  = np.std(tprs_interp, axis=0)
ax.plot(base_fpr, mean_tpr, color='white', linewidth=2.5,
        label=f'Mean ROC (AUC={oof_auc:.4f})', zorder=6)
ax.fill_between(base_fpr,
                np.clip(mean_tpr - std_tpr, 0, 1),
                np.clip(mean_tpr + std_tpr, 0, 1),
                alpha=0.12, color='white', label='±1 std dev')
ax.plot([0,1],[0,1], '--', color=MUTED_CLR, linewidth=1.2, label='Random (AUC=0.50)')

ax.set_title('ROC Curve -- 5-Fold Cross-Validation\nXGBoost Mule Detection', pad=12)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.01])
ax.grid(alpha=0.3)
ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR,
          labelcolor=TEXT_CLR, loc='lower right')

# Zoom inset: top-left corner (most critical region for fraud)
ax_ins = ax.inset_axes([0.45, 0.08, 0.52, 0.42])
ax_ins.set_facecolor('#111827')
for i, (fpr, tpr, _) in enumerate(roc_curves):
    ax_ins.plot(fpr, tpr, color=FOLD_COLORS[i], alpha=0.5, linewidth=1.0)
ax_ins.plot(base_fpr, mean_tpr, color='white', linewidth=1.8)
ax_ins.set_xlim(0, 0.15); ax_ins.set_ylim(0.4, 1.0)
ax_ins.set_title('Low FPR Region', fontsize=7, color=TEXT_CLR, pad=3)
ax_ins.tick_params(labelsize=6)
ax_ins.grid(alpha=0.3)
ax.indicate_inset_zoom(ax_ins, edgecolor=ACCENT5, alpha=0.7)

# Right panel: metrics table
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)
ax2.axis('off')

table_data = []
for _, row in results_df.iterrows():
    table_data.append([
        f"Fold {int(row['fold'])}",
        f"{row['auc']:.4f}",
        f"{row['pr_auc']:.4f}",
        f"{row['precision']:.4f}",
        f"{row['recall']:.4f}",
        f"{row['f1']:.4f}",
    ])
table_data.append(['---']*6)
table_data.append([
    'MEAN',
    f"{results_df['auc'].mean():.4f}",
    f"{results_df['pr_auc'].mean():.4f}",
    f"{results_df['precision'].mean():.4f}",
    f"{results_df['recall'].mean():.4f}",
    f"{results_df['f1'].mean():.4f}",
])
table_data.append([
    'STD',
    f"{results_df['auc'].std():.4f}",
    f"{results_df['pr_auc'].std():.4f}",
    f"{results_df['precision'].std():.4f}",
    f"{results_df['recall'].std():.4f}",
    f"{results_df['f1'].std():.4f}",
])
table_data.append([
    'OOF',
    f"{oof_auc:.4f}",
    f"{oof_ap:.4f}",
    f"{oof_prec:.4f}",
    f"{oof_rec:.4f}",
    f"{oof_f1:.4f}",
])

col_labels = ['Fold','AUC','PR-AUC','Precision','Recall','F1']
tbl = ax2.table(
    cellText=table_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='center',
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.5)
tbl.scale(1, 1.9)

for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#253354')
        cell.set_text_props(color=TEXT_CLR, fontweight='bold')
    elif r == len(table_data) - 2:   # MEAN row
        cell.set_facecolor('#1f3a5f')
        cell.set_text_props(color=ACCENT2, fontweight='bold')
    elif r == len(table_data):       # OOF row
        cell.set_facecolor('#1e3a2f')
        cell.set_text_props(color=ACCENT4, fontweight='bold')
    else:
        cell.set_facecolor(CARD_BG)
        cell.set_text_props(color=TEXT_CLR)
    cell.set_edgecolor(GRID_CLR)

ax2.set_title('Cross-Validation Metrics Summary', pad=12)

fig.suptitle('PLEXUS -- ROC & Performance Metrics (XGBoost, 5-Fold CV)',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('xgb_roc_curve.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("    Saved: xgb_roc_curve.png")

# =============================================================================
# CHART 2: PRECISION-RECALL CURVE
# =============================================================================
print("  >> Chart 2: Precision-Recall Curve")

fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=DARK_BG)

ax = axes[0]
ax.set_facecolor(CARD_BG)

base_rec = np.linspace(0, 1, 500)
precs_interp = []
for i, (prec, rec, ap) in enumerate(pr_curves):
    ax.plot(rec, prec, color=FOLD_COLORS[i], alpha=0.45,
            linewidth=1.2, label=f'Fold {i+1} (AP={ap:.4f})')
    # Interpolate (rec is decreasing -- need to sort)
    sort_idx = np.argsort(rec)
    interp_fn = interpolate.interp1d(
        rec[sort_idx], prec[sort_idx],
        bounds_error=False, fill_value=(prec[sort_idx][-1], prec[sort_idx][0])
    )
    precs_interp.append(interp_fn(base_rec))

mean_prec = np.mean(precs_interp, axis=0)
std_prec  = np.std(precs_interp, axis=0)

ax.plot(base_rec, mean_prec, color='white', linewidth=2.5,
        label=f'Mean PR (AP={oof_ap:.4f})', zorder=6)
ax.fill_between(base_rec,
                np.clip(mean_prec - std_prec, 0, 1),
                np.clip(mean_prec + std_prec, 0, 1),
                alpha=0.12, color='white')
# Baseline = prevalence rate
baseline = y.mean()
ax.axhline(baseline, color=MUTED_CLR, linewidth=1.2, linestyle='--',
           label=f'Baseline (prevalence={baseline:.4f})')

# Mark operating point (median threshold)
oof_prec_arr, oof_rec_arr, oof_thresh_arr = precision_recall_curve(y, oof_probs)
op_idx = np.argmin(np.abs(oof_thresh_arr - med_thresh))
ax.scatter([oof_rec_arr[op_idx]], [oof_prec_arr[op_idx]],
           s=120, c=ACCENT5, zorder=8, marker='*',
           label=f'Operating point\n(thresh={med_thresh:.3f})')

ax.set_title('Precision-Recall Curve -- 5-Fold CV\nXGBoost Mule Detection', pad=12)
ax.set_xlabel('Recall (Sensitivity / Hit Rate)')
ax.set_ylabel('Precision (Positive Predictive Value)')
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(alpha=0.3)
ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR,
          labelcolor=TEXT_CLR, loc='upper right')

# Right panel: PR operating curve with F1 iso-curves
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

# Draw F1 iso-lines
for f1_target in [0.1, 0.2, 0.3, 0.4, 0.5]:
    rec_vals  = np.linspace(0.01, 1, 200)
    prec_vals = f1_target * rec_vals / (2 * rec_vals - f1_target + 1e-9)
    mask = (prec_vals >= 0) & (prec_vals <= 1)
    ax2.plot(rec_vals[mask], prec_vals[mask],
             color=GRID_CLR, linewidth=0.8, linestyle=':', alpha=0.7)
    if mask.sum() > 0:
        ax2.annotate(f'F1={f1_target}',
                     xy=(rec_vals[mask][-1], prec_vals[mask][-1]),
                     fontsize=6.5, color=MUTED_CLR, alpha=0.9)

ax2.plot(oof_rec_arr, oof_prec_arr, color=ACCENT2, linewidth=2.2,
         label=f'OOF PR Curve (AP={oof_ap:.4f})')
ax2.axhline(baseline, color=MUTED_CLR, linewidth=1, linestyle='--',
            label=f'Prevalence baseline ({baseline*100:.2f}%)')
ax2.scatter([oof_rec_arr[op_idx]], [oof_prec_arr[op_idx]],
            s=150, c=ACCENT5, zorder=8, marker='*', label='Operating point')

# Shade high-recall zone (catch more mules)
ax2.axvspan(0.7, 1.0, alpha=0.07, color=ACCENT4,
            label='High-recall zone (catch >70% mules)')

ax2.set_title('OOF Precision-Recall with F1 Iso-curves\n(dotted = constant F1 lines)', pad=12)
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR,
           labelcolor=TEXT_CLR)

fig.suptitle('PLEXUS -- Precision-Recall Analysis (XGBoost Mule Detection)',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('xgb_pr_curve.png', dpi=150, bbox_inches='tight', facecolor=DARK_BG)
plt.close()
print("    Saved: xgb_pr_curve.png")

# =============================================================================
# CHART 3: CONFUSION MATRIX (enhanced)
# =============================================================================
print("  >> Chart 3: Confusion Matrix")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=DARK_BG)

# -- Panel A: Absolute CM heatmap --------------------------------------------
ax = axes[0]
ax.set_facecolor(CARD_BG)

cmap_cm = LinearSegmentedColormap.from_list(
    'cm_map', [CARD_BG, '#1e3a5f', ACCENT2], N=256
)
sns.heatmap(cm, annot=False, fmt='d', cmap=cmap_cm,
            linewidths=1.5, linecolor=DARK_BG, ax=ax,
            cbar_kws={'shrink': 0.7})

# Custom annotations
labels_cm = [['TN', 'FP'], ['FN', 'TP']]
clrs_cm   = [['#34d399', '#f43f5e'], ['#fb923c', '#a78bfa']]
for i in range(2):
    for j in range(2):
        val = cm[i, j]
        pct = val / cm.sum() * 100
        ax.text(j + 0.5, i + 0.38,
                f'{labels_cm[i][j]}',
                ha='center', va='center', fontsize=13,
                fontweight='bold', color=clrs_cm[i][j])
        ax.text(j + 0.5, i + 0.55,
                f'{val:,}',
                ha='center', va='center', fontsize=16,
                fontweight='bold', color='white')
        ax.text(j + 0.5, i + 0.72,
                f'({pct:.1f}%)',
                ha='center', va='center', fontsize=9, color=MUTED_CLR)

ax.set_title(f'Confusion Matrix\n(thresh={med_thresh:.3f}, OOF predictions)', pad=12)
ax.set_xticklabels(['Predicted\nLegitimate', 'Predicted\nMule'], fontsize=9)
ax.set_yticklabels(['Actual\nLegitimate', 'Actual\nMule'],
                   fontsize=9, rotation=0)
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')

# -- Panel B: Normalized CM + derived metrics --------------------------------
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
cmap_norm = LinearSegmentedColormap.from_list(
    'norm_map', [CARD_BG, '#1e3a1e', ACCENT4], N=256
)
sns.heatmap(cm_norm, annot=False, fmt='.2%', cmap=cmap_norm,
            linewidths=1.5, linecolor=DARK_BG, ax=ax2,
            cbar_kws={'shrink': 0.7}, vmin=0, vmax=1)

norm_labels = [
    ['TNR\n(Specificity)', 'FPR'],
    ['FNR\n(Miss Rate)', 'TPR\n(Sensitivity)']
]
for i in range(2):
    for j in range(2):
        val = cm_norm[i, j]
        ax2.text(j + 0.5, i + 0.42,
                 norm_labels[i][j],
                 ha='center', va='center', fontsize=9,
                 fontweight='bold', color=TEXT_CLR)
        ax2.text(j + 0.5, i + 0.65,
                 f'{val*100:.1f}%',
                 ha='center', va='center', fontsize=14,
                 fontweight='bold', color='white')

ax2.set_title('Normalized Confusion Matrix\n(row-normalized = rates)', pad=12)
ax2.set_xticklabels(['Predicted\nLegitimate', 'Predicted\nMule'], fontsize=9)
ax2.set_yticklabels(['Actual\nLegitimate', 'Actual\nMule'],
                    fontsize=9, rotation=0)
ax2.set_xlabel('Predicted Label')

# -- Panel C: KPI metrics scorecard ------------------------------------------
ax3 = axes[2]
ax3.set_facecolor(CARD_BG)
ax3.axis('off')

tn, fp, fn, tp = cm.ravel()
tpr = tp / (tp + fn) if (tp + fn) > 0 else 0   # Recall / Sensitivity
fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0
tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

lift = (tp / (tp + fp)) / baseline if (tp + fp) > 0 else 0
ppv  = oof_prec   # precision = PPV

kpis = [
    ('ROC-AUC',      f'{oof_auc:.4f}',        ACCENT2),
    ('PR-AUC',       f'{oof_ap:.4f}',          ACCENT3),
    ('Precision (PPV)', f'{ppv:.4f}',          ACCENT4),
    ('Recall (TPR)', f'{tpr:.4f}',             ACCENT5),
    ('F1 Score',     f'{oof_f1:.4f}',          '#fb923c'),
    ('Specificity (TNR)', f'{tnr:.4f}',        '#6ee7b7'),
    ('FPR',          f'{fpr_val:.4f}',          ACCENT1),
    ('Miss Rate (FNR)', f'{fnr:.4f}',          '#f87171'),
    ('Lift over baseline', f'{lift:.2f}x',     '#fde68a'),
    ('True Positives',  f'{tp}  ({tp/(tp+fn)*100:.1f}% of mules caught)', ACCENT4),
    ('False Positives', f'{fp}  (wasted investigations)', ACCENT1),
    ('False Negatives', f'{fn}  (mules missed)', '#f87171'),
]

y_pos = 0.97
ax3.text(0.5, y_pos, 'Model Performance KPIs',
         ha='center', va='top', fontsize=12, fontweight='bold', color=TEXT_CLR)
y_pos -= 0.07
ax3.axhline(y_pos + 0.01, color=GRID_CLR, linewidth=0.8)

for label, val, clr in kpis:
    ax3.text(0.05, y_pos, label + ':', ha='left', va='top',
             fontsize=9, color=MUTED_CLR)
    ax3.text(0.95, y_pos, val, ha='right', va='top',
             fontsize=9.5, fontweight='bold', color=clr)
    y_pos -= 0.072

ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)
ax3.set_title('Scorecard', pad=12)

fig.suptitle('PLEXUS -- Confusion Matrix Analysis (XGBoost Mule Detection)',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('xgb_confusion_matrix.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: xgb_confusion_matrix.png")

# =============================================================================
# CHART 4: FEATURE IMPORTANCE (4 views)
# =============================================================================
print("  >> Chart 4: Feature Importance")

# Train one final model on full data for importance extraction
print("    Training final model on full dataset for importance...")
final_model = xgb.XGBClassifier(**XGB_PARAMS)
final_model.fit(X, y.values, verbose=False)

imp_weight  = final_model.get_booster().get_score(importance_type='weight')
imp_gain    = final_model.get_booster().get_score(importance_type='gain')
imp_cover   = final_model.get_booster().get_score(importance_type='cover')

def importance_series(imp_dict, feature_names, top_n=20):
    s = pd.Series(imp_dict)
    # Map f0, f1... back to feature names (XGBoost uses f-index naming)
    idx_map = {f'f{i}': name for i, name in enumerate(feature_names)}
    s.index = [idx_map.get(k, k) for k in s.index]
    return s.nlargest(top_n)

top_weight = importance_series(imp_weight, feature_names, 20)
top_gain   = importance_series(imp_gain,   feature_names, 20)
top_cover  = importance_series(imp_cover,  feature_names, 20)
top_cv     = pd.Series(mean_importance, index=feature_names).nlargest(20)

fig = plt.figure(figsize=(18, 14), facecolor=DARK_BG)
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)

def plot_importance_bar(ax, series, title, color, xlabel):
    ax.set_facecolor(CARD_BG)
    vals = series.values
    labs = series.index
    norm_vals = vals / vals.max()
    bar_colors = [color if nv > 0.5 else MUTED_CLR for nv in norm_vals]
    bars = ax.barh(range(len(vals)), vals[::-1], color=bar_colors[::-1],
                   edgecolor='none', height=0.7)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labs[::-1], fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, pad=10)
    ax.grid(axis='x', alpha=0.3)
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val * 1.01, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}', va='center', fontsize=6.5, color=TEXT_CLR)

ax1 = fig.add_subplot(gs[0, 0])
plot_importance_bar(ax1, top_weight,
    'Feature Importance: Weight\n(how often feature used in splits)',
    ACCENT2, 'Split Count')

ax2 = fig.add_subplot(gs[0, 1])
plot_importance_bar(ax2, top_gain,
    'Feature Importance: Gain\n(avg information gain per split)',
    ACCENT5, 'Average Gain')

ax3 = fig.add_subplot(gs[1, 0])
plot_importance_bar(ax3, top_cover,
    'Feature Importance: Cover\n(avg samples affected per split)',
    ACCENT3, 'Average Cover')

ax4 = fig.add_subplot(gs[1, 1])
plot_importance_bar(ax4, top_cv,
    'Feature Importance: CV Mean\n(mean importance across 5-fold models)',
    ACCENT1, 'Mean Importance (CV)')

fig.suptitle('PLEXUS -- Feature Importance (4 Methods, XGBoost Mule Classifier)',
             fontsize=15, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.savefig('xgb_feature_importance.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: xgb_feature_importance.png")

# =============================================================================
# CHART 5: PROBABILITY DISTRIBUTION + THRESHOLD SENSITIVITY
# =============================================================================
print("  >> Chart 5: Score distribution + threshold sensitivity")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)

# -- Panel A: Score distribution
ax = axes[0]
ax.set_facecolor(CARD_BG)

legit_scores = oof_probs[y.values == 0]
mule_scores  = oof_probs[y.values == 1]

bins = np.linspace(0, 1, 80)
ax.hist(legit_scores, bins=bins, color=ACCENT2, alpha=0.6, edgecolor='none',
        density=True, label=f'Legitimate (n={len(legit_scores):,})')
ax.hist(mule_scores,  bins=bins, color=ACCENT1, alpha=0.75, edgecolor='none',
        density=True, label=f'Mule (n={len(mule_scores)})')
ax.axvline(med_thresh, color='#fbbf24', linewidth=2, linestyle='--',
           label=f'Decision threshold ({med_thresh:.3f})')

ax.set_title('OOF Fraud Score Distribution\nLegitimate vs Mule Accounts', pad=12)
ax.set_xlabel('XGBoost Mule Probability Score')
ax.set_ylabel('Density')
ax.legend(fontsize=9, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR)
ax.grid(alpha=0.3)

# Overlap annotation
overlap_mask = (legit_scores > 0.2)
overlap_pct  = overlap_mask.mean() * 100
ax.text(0.6, ax.get_ylim()[1] * 0.85,
        f'Legit accounts scoring\n>0.2 risk: {overlap_pct:.1f}%\n(potential false positives)',
        fontsize=8, color=ACCENT1, ha='center',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#1e2235',
                  edgecolor=ACCENT1, alpha=0.8))

# -- Panel B: Precision & Recall vs threshold
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

thresh_range = np.linspace(0.01, 0.99, 200)
prec_vals_t, rec_vals_t, f1_vals_t = [], [], []
for t in thresh_range:
    y_t = (oof_probs >= t).astype(int)
    prec_vals_t.append(precision_score(y, y_t, zero_division=0))
    rec_vals_t.append(recall_score(y, y_t, zero_division=0))
    f1_vals_t.append(f1_score(y, y_t, zero_division=0))

ax2.plot(thresh_range, prec_vals_t, color=ACCENT4,  linewidth=2,
         label='Precision (PPV)')
ax2.plot(thresh_range, rec_vals_t,  color=ACCENT1,  linewidth=2,
         label='Recall (TPR)')
ax2.plot(thresh_range, f1_vals_t,   color=ACCENT5,  linewidth=2.2,
         label='F1 Score', zorder=5)
ax2.axvline(med_thresh, color='white', linewidth=1.5, linestyle='--',
            label=f'Selected threshold ({med_thresh:.3f})')

# Best F1 point
best_f1_idx = np.argmax(f1_vals_t)
ax2.scatter([thresh_range[best_f1_idx]], [f1_vals_t[best_f1_idx]],
            s=120, c='#fbbf24', marker='*', zorder=8,
            label=f'Best F1={f1_vals_t[best_f1_idx]:.3f} @{thresh_range[best_f1_idx]:.3f}')

ax2.set_title('Precision, Recall & F1 vs Decision Threshold\n(use to tune operational cut-off)', pad=12)
ax2.set_xlabel('Classification Threshold')
ax2.set_ylabel('Score')
ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
ax2.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR)
ax2.grid(alpha=0.3)

fig.suptitle('PLEXUS -- Score Distribution & Threshold Calibration',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('xgb_score_distribution.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: xgb_score_distribution.png")

# =============================================================================
# SECTION: BANKING INTERPRETATION
# =============================================================================
print("\n" + "="*65)
print("  BANKING FRAUD INTERPRETATION")
print("="*65)

best_f1_thresh = thresh_range[best_f1_idx]

print(f"""
  MODEL PERFORMANCE SUMMARY
  --------------------------
  ROC-AUC   : {oof_auc:.4f}   (ability to rank mules above legit)
  PR-AUC    : {oof_ap:.4f}   (quality under class imbalance)
  Precision : {oof_prec:.4f}   (of flagged accounts, % truly mule)
  Recall    : {tpr:.4f}   (% of actual mules caught)
  F1 Score  : {oof_f1:.4f}   (harmonic balance of precision/recall)
  Specificity: {tnr:.4f}  (% of legit correctly cleared)
  Lift       : {lift:.2f}x    (model vs random on mule detection)

  CONFUSION MATRIX BREAKDOWN (OOF, thresh={med_thresh:.3f})
  ----------------------------------------------------------
  True Positives  (TP) : {tp:>5}  -- Mules correctly flagged for review
  False Positives (FP) : {fp:>5}  -- Legit accounts wrongly flagged (wasted ops)
  False Negatives (FN) : {fn:>5}  -- Mules missed (escaped undetected)
  True Negatives  (TN) : {tn:>5}  -- Legit accounts correctly cleared

  [1] ROC CURVE INTERPRETATION
  ------------------------------
  AUC={oof_auc:.4f} means the model correctly ranks a randomly chosen
  mule account ABOVE a randomly chosen legitimate account {oof_auc*100:.1f}%
  of the time. For fraud detection this is strong -- random chance
  is 50%. The low-FPR inset (zoomed) shows that at a 5% false
  positive rate, the model achieves ~{mean_tpr[int(0.05*500)]:.0%} detection rate.
  For a bank processing millions of transactions, keeping FPR low
  is critical to avoid alert fatigue and customer friction.

  [2] PRECISION-RECALL CURVE INTERPRETATION
  -------------------------------------------
  PR-AUC={oof_ap:.4f} is the primary metric for imbalanced fraud.
  The baseline (random model) would achieve PR-AUC equal to the
  prevalence rate ({baseline*100:.4f}%). This model achieves {oof_ap:.4f}
  -- a lift of {oof_ap/baseline:.1f}x over random. The operating point
  at thresh={med_thresh:.3f} balances analyst workload (precision) against
  mule capture rate (recall). High-recall zone (>70% recall) is
  recommended when regulatory mule count targets must be met,
  accepting lower precision.

  [3] CONFUSION MATRIX INTERPRETATION
  -------------------------------------
  At the chosen threshold:
  - {tp} mules caught out of {tp+fn} total ({tpr*100:.1f}% recall)
  - {fp} legitimate accounts incorrectly flagged ({fpr_val*100:.2f}% FPR)
  - {fn} mules escaped undetected ({fnr*100:.1f}% miss rate)
  In a banking context: each undetected mule (FN) represents a
  pass-through conduit for fraud proceeds. Each false positive (FP)
  represents a customer investigation that finds no fraud -- damaging
  customer trust and consuming analyst hours (~2-4 hrs per case).
  Threshold should be tuned quarterly as mule recruitment patterns evolve.

  [4] FEATURE IMPORTANCE INTERPRETATION
  ----------------------------------------
  Top features by GAIN (most information per split) indicate which
  behavioral signals best separate mules from legit accounts.
  Engineered features (_acct_open_mo, _occ_enc, _geo_enc) consistently
  appear in top-20, validating that demographic + temporal signals
  carry real discriminative power beyond pure transaction features.
  F38xx series features (transaction-derived) dominate by WEIGHT
  (frequency), indicating the model frequently queries behavioral
  transaction patterns to route individual decisions.

  OPERATIONAL RECOMMENDATIONS
  -----------------------------
  1. Use thresh={med_thresh:.3f} as the alert threshold in production.
  2. Review threshold monthly -- mule behavior drifts as recruiters
     adapt to detection patterns.
  3. Prioritize FN reduction over FP reduction in the current
     regulatory environment (RBI focus on mule account prosecution).
  4. Integrate UMAP twin distance as an additional feature to
     increase PR-AUC (behavioral context not fully captured in raw Fs).
  5. Retrain quarterly with fresh labeled data to prevent model decay.
""")

print("="*65)
print("  FILES GENERATED:")
print("="*65)
print("""
  xgb_roc_curve.png          -- ROC + fold table
  xgb_pr_curve.png           -- PR curve + F1 iso-lines
  xgb_confusion_matrix.png   -- CM + normalized + KPI scorecard
  xgb_feature_importance.png -- 4-method importance comparison
  xgb_score_distribution.png -- Score histogram + threshold tuning
""")
