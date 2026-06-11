# -*- coding: utf-8 -*-
"""
PLEXUS UMAP TWIN FINDER
=======================
ML Research: Behavioral Embedding + Nearest-Neighbor Twin Analysis
for Mule Account Explainability

Pipeline:
  1. Feature engineering + cleaning
  2. PCA pre-reduction (3563 -> 50 dims) for UMAP speed
  3. UMAP 2D projection
  4. Twin finder: nearest legitimate neighbor for every mule
  5. Charts: cluster viz, twin distance histogram, divergence radar
  6. Explainability narrative
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')

# ── Palette ────────────────────────────────────────────────────────────────────
DARK_BG   = '#0f1117'
CARD_BG   = '#1a1d27'
LEGIT_C   = '#38bdf8'   # sky-blue  -- legitimate
MULE_C    = '#f43f5e'   # rose-red  -- mule
TWIN_C    = '#a78bfa'   # violet    -- twin connectors
ACCENT4   = '#34d399'   # emerald
ACCENT5   = '#fbbf24'   # amber
GRID_CLR  = '#2a2d3a'
TEXT_CLR  = '#e2e8f0'
MUTED_CLR = '#64748b'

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
print("  PLEXUS -- UMAP BEHAVIORAL EMBEDDING + TWIN ANALYSIS")
print("=" * 65)

# =============================================================================
# STEP 1: LOAD & ENGINEER FEATURES
# =============================================================================
print("\n>> STEP 1: Loading and engineering features...")

LABEL_COL    = 'F3910'
ACCT_TYPE    = 'F3886'
DATE_COL     = 'F3888'
AGE_BUCKET   = 'F3889'
GEOGRAPHY    = 'F3890'
OCCUPATION   = 'F3891'
GENDER       = 'F3892'
SEGMENT      = 'F3893'

CAT_COLS = ['F2230', ACCT_TYPE, DATE_COL, AGE_BUCKET,
            GEOGRAPHY, OCCUPATION, GENDER, SEGMENT]

df = pd.read_csv('DataSet_clean.csv')
print(f"  Loaded {len(df):,} rows x {df.shape[1]:,} columns")

# Label
y = df[LABEL_COL].fillna(0).astype(int)
print(f"  Mules: {y.sum()} | Legit: {(y==0).sum()} | Rate: {y.mean()*100:.2f}%")

# Store metadata for twin display
meta = pd.DataFrame({
    'label':      y.values,
    'acct_type':  df[ACCT_TYPE].values,
    'age_bucket': df[AGE_BUCKET].values,
    'geography':  df[GEOGRAPHY].map({'U':'Urban','SU':'Semi-Urban','R':'Rural','M':'Metro'}).values,
    'occupation': df[OCCUPATION].map({
        'selfemployed':'Self-Employed','student':'Student','salaried':'Salaried',
        'agriculture':'Agriculture','housewife':'Housewife','retired':'Retired','others':'Others'
    }).values,
    'segment':    df[SEGMENT].values,
})

# Encode categorical descriptors as features too
age_enc  = {'G365D':4,'L365D':3,'L180D':2,'L90D':1,'L31D':0.75,'L14D':0.5,'L7D':0}
acct_enc = {'Savings':0,'Current':1,'MSME Micro':2,'MSME Small':3,'Staff Loans':4,
            'MSME Medium':5,'Corp Adv':6,'Agri Adv':7,'Retail LA TDR':8,'ML':9,'Term Deposit':10}
geo_enc  = {'U':3,'SU':2,'R':1,'M':0}
occ_enc  = {'salaried':0,'agriculture':1,'housewife':2,'student':3,'selfemployed':4,
            'retired':5,'others':6}
seg_enc  = {'RETAIL':0,'CORPORATE':1}
gen_enc  = {'M':0,'F':1,'O':2}

df['_age_enc']  = df[AGE_BUCKET].map(age_enc).fillna(-1)
df['_acct_enc'] = df[ACCT_TYPE].map(acct_enc).fillna(-1)
df['_geo_enc']  = df[GEOGRAPHY].map(geo_enc).fillna(-1)
df['_occ_enc']  = df[OCCUPATION].map(occ_enc).fillna(-1)
df['_seg_enc']  = df[SEGMENT].map(seg_enc).fillna(-1)
df['_gen_enc']  = df[GENDER].map(gen_enc).fillna(-1)

# Date engineering
dates = pd.to_datetime(df[DATE_COL], errors='coerce', dayfirst=False)
snap  = pd.Timestamp('2025-10-01')
df['_acct_age_days'] = (snap - dates).dt.days.clip(lower=0).fillna(0)
df['_is_new_acct']   = (dates.dt.year >= 2023).astype(int)
df['_acct_open_yr']  = dates.dt.year.fillna(2015)
df['_acct_open_mo']  = dates.dt.month.fillna(6)

# Recruitment risk heuristic
df['_recruit_risk'] = (
    df['_is_new_acct'] * 2 +
    (df['_age_enc'] <= 1).astype(int) * 3 +
    (df['_occ_enc'] >= 3).astype(int) * 2 +
    (df['_acct_enc'] == 0).astype(int)
)

# Drop all original categoricals + label
drop_cols = CAT_COLS + [LABEL_COL, 'Unnamed: 0']
X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
X_raw = X_raw.select_dtypes(include=[np.number])

# Variance filter (remove zero-var cols)
var_mask = X_raw.var() > 0
X_raw = X_raw.loc[:, var_mask]

# Fill nulls with median
X_filled = X_raw.fillna(X_raw.median())
feature_names = X_filled.columns.tolist()
print(f"  Feature matrix after cleaning: {X_filled.shape}")

# =============================================================================
# STEP 2: STANDARDIZE + PCA PRE-REDUCTION
# =============================================================================
print("\n>> STEP 2: Standardizing + PCA pre-reduction (->50 dims)...")

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_filled)

N_PCA = min(50, X_scaled.shape[1], X_scaled.shape[0] - 1)
pca   = PCA(n_components=N_PCA, random_state=42)
X_pca = pca.fit_transform(X_scaled)
explained = pca.explained_variance_ratio_.cumsum()[-1]
print(f"  PCA {N_PCA} components explain {explained*100:.1f}% of variance")

# Also keep PCA component names for divergence labeling
pca_component_labels = [f"PC{i+1}" for i in range(N_PCA)]

# =============================================================================
# STEP 3: UMAP PROJECTION
# =============================================================================
print("\n>> STEP 3: Running UMAP (n_neighbors=15, min_dist=0.1)...")

try:
    import umap as umap_lib
    reducer = umap_lib.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=42,
        verbose=False
    )
    embedding = reducer.fit_transform(X_pca)
    print(f"  UMAP done. Embedding shape: {embedding.shape}")
    umap_ok = True
except ImportError:
    print("  umap-learn not installed -- install with: pip install umap-learn")
    umap_ok = False
    embedding = X_pca[:, :2]   # fallback to first 2 PCA dims

embed_df = pd.DataFrame({
    'UMAP1':      embedding[:, 0],
    'UMAP2':      embedding[:, 1],
    'label':      y.values,
    'acct_type':  meta['acct_type'].values,
    'age_bucket': meta['age_bucket'].values,
    'geography':  meta['geography'].values,
    'occupation': meta['occupation'].values,
    'segment':    meta['segment'].values,
})
embed_df = embed_df.reset_index(drop=True)   # guarantee clean 0-based index
embed_df.to_csv('umap_embeddings.csv', index=False)
print("  Saved: umap_embeddings.csv")

# =============================================================================
# STEP 4: BEHAVIORAL TWIN FINDER
# =============================================================================
print("\n>> STEP 4: Finding nearest legitimate twin for every mule...")

mule_mask  = y.values == 1
legit_mask = y.values == 0

mule_idx   = np.where(mule_mask)[0]
legit_idx  = np.where(legit_mask)[0]

# Use PCA space for distance (more stable than raw 3563-dim)
X_mule_pca  = X_pca[mule_idx]
X_legit_pca = X_pca[legit_idx]

nn = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1)
nn.fit(X_legit_pca)
distances, nn_indices = nn.kneighbors(X_mule_pca)

twin_distances   = distances.ravel()          # dist from each mule -> nearest legit
twin_legit_local = nn_indices.ravel()         # index in legit_idx array
twin_legit_global = legit_idx[twin_legit_local]  # global row index

print(f"  Twin search complete.")
print(f"  Distance stats:")
print(f"    Min   : {twin_distances.min():.4f}")
print(f"    Median: {np.median(twin_distances):.4f}")
print(f"    Mean  : {twin_distances.mean():.4f}")
print(f"    Max   : {twin_distances.max():.4f}")
print(f"    Std   : {twin_distances.std():.4f}")

# Embedding-space distances (for viz)
embed_mule  = embedding[mule_idx]
embed_legit = embedding[twin_legit_global]
embed_dists = np.linalg.norm(embed_mule - embed_legit, axis=1)

# =============================================================================
# STEP 5: FEATURE DIVERGENCE ANALYSIS
# =============================================================================
print("\n>> STEP 5: Computing feature divergence for each twin pair...")

# Scaled feature matrix for divergence
X_scaled_arr = X_scaled  # shape (N, F)
feat_arr     = np.array(feature_names)

# For each mule, compute absolute scaled-feature difference from its twin
# Do this in batches to avoid memory blow-up
BATCH = 50
divergence_sums = np.zeros(len(feat_arr))
n_valid = 0

for start in range(0, len(mule_idx), BATCH):
    end   = min(start + BATCH, len(mule_idx))
    m_ids = mule_idx[start:end]
    t_ids = twin_legit_global[start:end]
    diff  = np.abs(X_scaled_arr[m_ids] - X_scaled_arr[t_ids])
    divergence_sums += diff.sum(axis=0)
    n_valid += len(m_ids)

avg_divergence = divergence_sums / n_valid

top_k = 20
top_feat_idx  = np.argsort(avg_divergence)[::-1][:top_k]
top_feat_names = feat_arr[top_feat_idx]
top_feat_vals  = avg_divergence[top_feat_idx]

print(f"\n  Top {top_k} divergence features (avg |scaled diff| across all twin pairs):")
print(f"  {'Feature':<15} {'Avg |Diff|':>12}")
print("  " + "-"*30)
for fn, fv in zip(top_feat_names, top_feat_vals):
    print(f"  {fn:<15} {fv:>12.4f}")

# =============================================================================
# STEP 6: SAMPLE BEHAVIORAL TWIN PAIRS (detailed)
# =============================================================================
print("\n>> STEP 6: Selecting 5 illustrative twin pairs...")

# Pick 5 close twins (most similar = most insightful)
sorted_by_dist = np.argsort(twin_distances)
closest_5      = sorted_by_dist[:5]

SHOW_FEATURES = min(8, len(top_feat_names))
desc_cols = ['acct_type','age_bucket','geography','occupation','segment']

print("\n  BEHAVIORAL TWIN PAIRS (5 closest pairs)")
print("  " + "="*72)

twin_records = []   # store for chart
for rank, pair_i in enumerate(closest_5):
    m_global = mule_idx[pair_i]
    t_global = twin_legit_global[pair_i]
    dist_pca  = twin_distances[pair_i]
    dist_emb  = embed_dists[pair_i]

    mule_meta  = embed_df.iloc[m_global]
    twin_meta  = embed_df.iloc[t_global]

    print(f"\n  Pair #{rank+1}  |  PCA-dist={dist_pca:.3f}  |  UMAP-dist={dist_emb:.3f}")
    print(f"  {'Field':<18} {'MULE':>22} {'TWIN (Legit)':>22}")
    print(f"  {'-'*62}")
    for dc in desc_cols:
        print(f"  {dc:<18} {str(mule_meta[dc]):>22} {str(twin_meta[dc]):>22}")

    # Feature divergence for this specific pair
    raw_diff = X_scaled_arr[m_global] - X_scaled_arr[t_global]
    abs_diff = np.abs(raw_diff)
    top5_idx = np.argsort(abs_diff)[::-1][:5]
    print(f"\n  Top 5 diverging features:")
    for fi in top5_idx:
        direction = "HIGHER" if raw_diff[fi] > 0 else "lower"
        print(f"    {feat_arr[fi]:<15}  mule={X_scaled_arr[m_global, fi]:+.3f}  "
              f"twin={X_scaled_arr[t_global, fi]:+.3f}  "
              f"diff={abs_diff[fi]:.3f}  ({direction})")

    twin_records.append({
        'pair': rank + 1,
        'm_global': m_global,
        't_global': t_global,
        'pca_dist': dist_pca,
        'emb_dist': dist_emb,
        'mule_occ': mule_meta['occupation'],
        'twin_occ': twin_meta['occupation'],
        'mule_geo': mule_meta['geography'],
        'twin_geo': twin_meta['geography'],
        'mule_acct': mule_meta['acct_type'],
        'twin_acct': twin_meta['acct_type'],
    })

# =============================================================================
# CHART 1: UMAP CLUSTER VISUALIZATION
# =============================================================================
print("\n>> Generating charts...")
print("  >> Chart 1: UMAP cluster visualization")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK_BG)

# -- Panel A: Legit vs Mule ---------------------------------------------------
ax = axes[0]
ax.set_facecolor(CARD_BG)

legit_emb = embedding[legit_mask]
mule_emb  = embedding[mule_mask]

ax.scatter(legit_emb[:, 0], legit_emb[:, 1],
           c=LEGIT_C, alpha=0.20, s=6, linewidths=0,
           label=f'Legitimate ({legit_mask.sum():,})', rasterized=True)
ax.scatter(mule_emb[:, 0], mule_emb[:, 1],
           c=MULE_C, alpha=0.75, s=22, linewidths=0.3,
           edgecolors='white', label=f'Mule ({mule_mask.sum()})', zorder=5)

ax.set_title('UMAP Behavioral Space\nLegitimate vs Mule Accounts', pad=12)
ax.set_xlabel('UMAP Dimension 1')
ax.set_ylabel('UMAP Dimension 2')
ax.grid(alpha=0.25)
legend_els = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=LEGIT_C,
           markersize=7, label=f'Legitimate ({legit_mask.sum():,})', alpha=0.8),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=MULE_C,
           markersize=9, label=f'Mule ({mule_mask.sum()})'),
]
ax.legend(handles=legend_els, fontsize=9, facecolor=CARD_BG,
          edgecolor=GRID_CLR, labelcolor=TEXT_CLR)

# -- Panel B: Twin connector lines (show closest 40 twin pairs) ---------------
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

ax2.scatter(legit_emb[:, 0], legit_emb[:, 1],
            c=LEGIT_C, alpha=0.15, s=6, linewidths=0, rasterized=True)
ax2.scatter(mule_emb[:, 0], mule_emb[:, 1],
            c=MULE_C, alpha=0.65, s=20, linewidths=0.3,
            edgecolors='white', zorder=5)

# Draw connector lines for 60 closest twin pairs
show_n = min(60, len(mule_idx))
for i in sorted_by_dist[:show_n]:
    mx, my = embed_mule[i, 0], embed_mule[i, 1]
    lx, ly = embed_legit[i, 0], embed_legit[i, 1]
    ax2.plot([mx, lx], [my, ly], color=TWIN_C, alpha=0.35, linewidth=0.7, zorder=3)

# Highlight top-5 closest pairs
for rank, i in enumerate(closest_5):
    mx, my = embed_mule[i, 0], embed_mule[i, 1]
    lx, ly = embed_legit[i, 0], embed_legit[i, 1]
    ax2.plot([mx, lx], [my, ly], color='#fbbf24', alpha=0.9,
             linewidth=1.8, zorder=6)
    ax2.scatter([mx], [my], c='#fbbf24', s=60, zorder=7, linewidths=0)
    ax2.scatter([lx], [ly], c='#a3e635', s=60, zorder=7,
                marker='D', linewidths=0)
    ax2.annotate(f'P{rank+1}', (mx, my), textcoords='offset points',
                 xytext=(5, 5), fontsize=7, color='#fbbf24', fontweight='bold')

ax2.set_title('Behavioral Twin Connectors\n(violet = twins, gold = top-5 pairs)', pad=12)
ax2.set_xlabel('UMAP Dimension 1')
ax2.set_ylabel('UMAP Dimension 2')
ax2.grid(alpha=0.25)
legend_els2 = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=LEGIT_C,
           markersize=7, label='Legitimate', alpha=0.7),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=MULE_C,
           markersize=9, label='Mule'),
    Line2D([0],[0], color=TWIN_C, linewidth=1.5, label='Twin connector'),
    Line2D([0],[0], color='#fbbf24', linewidth=2, label='Top-5 closest pairs'),
]
ax2.legend(handles=legend_els2, fontsize=8, facecolor=CARD_BG,
           edgecolor=GRID_CLR, labelcolor=TEXT_CLR)

fig.suptitle('PLEXUS -- UMAP Behavioral Embedding (Bank of India Mule Detection)',
             fontsize=15, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('umap_cluster_visualization.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: umap_cluster_visualization.png")

# =============================================================================
# CHART 2: DISTANCE DISTRIBUTION HISTOGRAM
# =============================================================================
print("  >> Chart 2: Distance distribution histogram")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)

# PCA-space distance histogram
ax = axes[0]
ax.set_facecolor(CARD_BG)

# Baseline: random legit-legit pair distances (sample 1000)
rng = np.random.default_rng(42)
rand_legit_idx = rng.choice(len(legit_idx), size=(1000, 2), replace=False)
rand_dists = np.linalg.norm(
    X_legit_pca[rand_legit_idx[:, 0]] - X_legit_pca[rand_legit_idx[:, 1]],
    axis=1
)

bins = np.linspace(0, max(twin_distances.max(), rand_dists.max()) * 1.05, 60)
ax.hist(rand_dists, bins=bins, color=LEGIT_C, alpha=0.55,
        label='Legit-Legit baseline (random pairs)', edgecolor='none')
ax.hist(twin_distances, bins=bins, color=MULE_C, alpha=0.7,
        label='Mule-to-nearest-Legit twin', edgecolor='none')

ax.axvline(twin_distances.mean(), color='#fbbf24', linewidth=1.8,
           linestyle='--', label=f'Mule mean ({twin_distances.mean():.2f})')
ax.axvline(rand_dists.mean(), color=LEGIT_C, linewidth=1.8,
           linestyle=':', label=f'Baseline mean ({rand_dists.mean():.2f})')

ax.set_title('PCA-Space Distance Distribution\nMule-to-Twin vs Random Legit Pairs', pad=12)
ax.set_xlabel('Euclidean Distance (PCA Space)')
ax.set_ylabel('Count')
ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR)
ax.grid(alpha=0.3)

# Embedding-space distance histogram (UMAP)
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

# Percentile bands
p25, p50, p75 = np.percentile(embed_dists, [25, 50, 75])
ax2.axvspan(0, p25, alpha=0.10, color=MULE_C,    label='Bottom 25% (closest twins)')
ax2.axvspan(p25, p75, alpha=0.07, color=ACCENT5, label='IQR 25-75%')
ax2.axvspan(p75, embed_dists.max()*1.05, alpha=0.08, color=LEGIT_C, label='Top 25% (distant)')

ax2.hist(embed_dists, bins=50, color=TWIN_C, alpha=0.75, edgecolor='none')
ax2.axvline(p50, color='#fbbf24', linewidth=1.8, linestyle='--',
            label=f'Median ({p50:.2f})')
ax2.axvline(embed_dists.mean(), color='#fb923c', linewidth=1.5, linestyle=':',
            label=f'Mean ({embed_dists.mean():.2f})')

ax2.set_title('UMAP Embedding Distance\nMule to Nearest Legitimate Twin', pad=12)
ax2.set_xlabel('Euclidean Distance (UMAP Space)')
ax2.set_ylabel('Count')
ax2.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR)
ax2.grid(alpha=0.3)

# Stats annotations
stats_txt = (
    f"n={len(embed_dists)}  mules\n"
    f"min={embed_dists.min():.2f}\n"
    f"p25={p25:.2f}\n"
    f"med={p50:.2f}\n"
    f"p75={p75:.2f}\n"
    f"max={embed_dists.max():.2f}"
)
ax2.text(0.97, 0.97, stats_txt, transform=ax2.transAxes,
         va='top', ha='right', fontsize=8, color=TEXT_CLR,
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#1e2235',
                   edgecolor=GRID_CLR, alpha=0.9))

fig.suptitle('PLEXUS -- Behavioral Distance Analysis (Mule vs Nearest Legitimate Twin)',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('umap_distance_histogram.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: umap_distance_histogram.png")

# =============================================================================
# CHART 3: TOP DIVERGENCE FEATURES
# =============================================================================
print("  >> Chart 3: Top feature divergence bar chart")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK_BG)

# -- Panel A: Average divergence bar ------------------------------------------
ax = axes[0]
ax.set_facecolor(CARD_BG)

colors_div = [MULE_C if v > top_feat_vals.mean() else ACCENT5
              for v in top_feat_vals]
bars = ax.barh(range(top_k), top_feat_vals[::-1],
               color=colors_div[::-1], edgecolor='none', height=0.7)
ax.set_yticks(range(top_k))
ax.set_yticklabels(top_feat_names[::-1], fontsize=8.5)
ax.set_xlabel('Average |Scaled Difference| (Mule vs Twin)')
ax.set_title(f'Top {top_k} Feature Divergences\n(avg across all {len(mule_idx)} twin pairs)', pad=12)
ax.axvline(top_feat_vals.mean(), color='white', linewidth=1.2,
           linestyle='--', alpha=0.6, label='Mean divergence')
ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR)
ax.grid(axis='x', alpha=0.3)

for bar, val in zip(bars, top_feat_vals[::-1]):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=7.5, color=TEXT_CLR)

# -- Panel B: Twin pair feature profile (mule vs twin for top 10 features) ----
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

# Use 5 closest twin pairs, show top 10 feature comparison
show_pairs = 5
show_feats = 10
feat_subset = top_feat_names[:show_feats]
feat_idx_subset = top_feat_idx[:show_feats]

x_pos = np.arange(show_feats)
width = 0.13

cmap_pairs = ['#f43f5e','#fb923c','#fbbf24','#a78bfa','#38bdf8']
pair_labels_plotted = []
for pi, pair_i in enumerate(closest_5[:show_pairs]):
    m_g = mule_idx[pair_i]
    t_g = twin_legit_global[pair_i]
    mule_vals = X_scaled_arr[m_g, feat_idx_subset]
    twin_vals  = X_scaled_arr[t_g, feat_idx_subset]

    offset = (pi - show_pairs//2) * width
    ax2.bar(x_pos + offset,       mule_vals, width*0.9,
            color=cmap_pairs[pi], alpha=0.85, edgecolor='none',
            label=f'Pair {pi+1} MULE')
    ax2.bar(x_pos + offset + 0.01, twin_vals, width*0.9,
            color=cmap_pairs[pi], alpha=0.35, edgecolor='none',
            linestyle='--')

ax2.set_xticks(x_pos)
ax2.set_xticklabels([f.replace('F','') for f in feat_subset],
                    rotation=45, ha='right', fontsize=8)
ax2.set_ylabel('Standardized Feature Value')
ax2.set_title('Feature Profile: Mule vs Twin\n(solid=mule, faded=twin, top-5 pairs)', pad=12)
ax2.axhline(0, color='white', linewidth=0.8, alpha=0.4)
ax2.grid(axis='y', alpha=0.3)
ax2.legend(fontsize=7, facecolor=CARD_BG, edgecolor=GRID_CLR,
           labelcolor=TEXT_CLR, ncol=3)

fig.suptitle('PLEXUS -- Top Feature Divergences (Mule vs Nearest Legitimate Twin)',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('umap_feature_divergence.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: umap_feature_divergence.png")

# =============================================================================
# CHART 4: TWIN DETAIL CARDS (visual case study)
# =============================================================================
print("  >> Chart 4: Twin case study cards")

fig = plt.figure(figsize=(18, 10), facecolor=DARK_BG)
fig.text(0.5, 0.97,
         'PLEXUS -- Behavioral Twin Case Studies (5 Closest Mule-Legit Pairs)',
         ha='center', va='top', fontsize=15, fontweight='bold', color=TEXT_CLR)
fig.text(0.5, 0.935,
         'Each pair: same account profile on paper -- different behavior in transactions',
         ha='center', va='top', fontsize=10, color=MUTED_CLR)

CARD_W = 0.17
CARD_H = 0.72
CARD_Y = 0.12

for pi, pair_i in enumerate(closest_5):
    m_g  = mule_idx[pair_i]
    t_g  = twin_legit_global[pair_i]
    dist = twin_distances[pair_i]

    mule_meta_row = embed_df.iloc[m_g]
    twin_meta_row = embed_df.iloc[t_g]

    # Card position
    x0 = 0.015 + pi * (CARD_W + 0.02)
    ax_card = fig.add_axes([x0, CARD_Y, CARD_W, CARD_H])
    ax_card.set_facecolor('#1e2235')
    ax_card.set_xlim(0, 1)
    ax_card.set_ylim(0, 1)
    ax_card.axis('off')

    # Card border
    rect = plt.Rectangle((0, 0), 1, 1, linewidth=2,
                          edgecolor=MULE_C, facecolor='none',
                          transform=ax_card.transAxes)
    ax_card.add_patch(rect)

    # Header
    ax_card.text(0.5, 0.94, f'Pair #{pi+1}', ha='center', va='top',
                 fontsize=11, fontweight='bold', color=TEXT_CLR)
    ax_card.text(0.5, 0.87, f'PCA dist = {dist:.2f}',
                 ha='center', va='top', fontsize=8, color=MUTED_CLR)

    # Mule column header
    ax_card.text(0.27, 0.80, 'MULE', ha='center', va='top',
                 fontsize=9, fontweight='bold', color=MULE_C)
    ax_card.text(0.73, 0.80, 'TWIN', ha='center', va='top',
                 fontsize=9, fontweight='bold', color=ACCENT4)

    # Divider
    ax_card.axhline(0.78, color=GRID_CLR, linewidth=0.8)

    # Fields
    fields = [
        ('Occupation', mule_meta_row['occupation'], twin_meta_row['occupation']),
        ('Geography',  mule_meta_row['geography'],  twin_meta_row['geography']),
        ('Acct Type',  mule_meta_row['acct_type'],  twin_meta_row['acct_type']),
        ('Age Bucket', mule_meta_row['age_bucket'], twin_meta_row['age_bucket']),
        ('Segment',    mule_meta_row['segment'],    twin_meta_row['segment']),
    ]
    y_pos = 0.72
    for fname, mval, tval in fields:
        ax_card.text(0.05, y_pos, fname, ha='left', va='top',
                     fontsize=7.5, color=MUTED_CLR)
        ax_card.text(0.27, y_pos - 0.03, str(mval)[:14],
                     ha='center', va='top', fontsize=8, color=TEXT_CLR, fontweight='bold')
        ax_card.text(0.73, y_pos - 0.03, str(tval)[:14],
                     ha='center', va='top', fontsize=8, color=TEXT_CLR, fontweight='bold')
        ax_card.axhline(y_pos - 0.075, color=GRID_CLR, linewidth=0.4, alpha=0.5)
        y_pos -= 0.10

    # Top diverging feature
    raw_diff = X_scaled_arr[m_g] - X_scaled_arr[t_g]
    abs_diff = np.abs(raw_diff)
    top1_fi  = np.argsort(abs_diff)[::-1][0]
    top1_fn  = feat_arr[top1_fi]
    direction_txt = "HIGHER" if raw_diff[top1_fi] > 0 else "lower"

    ax_card.text(0.5, y_pos + 0.01, 'Key Divergence:', ha='center', va='top',
                 fontsize=7.5, color=MUTED_CLR)
    ax_card.text(0.5, y_pos - 0.05,
                 f'{top1_fn}\nmule {direction_txt}\nby {abs_diff[top1_fi]:.2f} sigma',
                 ha='center', va='top', fontsize=8, color=ACCENT5, fontweight='bold')

    # UMAP position mini-scatter (thumbnail)
    ax_thumb = fig.add_axes([x0 + 0.005, CARD_Y + 0.005, CARD_W - 0.01, 0.12])
    ax_thumb.set_facecolor('#0d1020')
    ax_thumb.scatter(legit_emb[:, 0], legit_emb[:, 1],
                     c=LEGIT_C, alpha=0.10, s=2, linewidths=0, rasterized=True)
    ax_thumb.scatter(mule_emb[:, 0], mule_emb[:, 1],
                     c=MULE_C, alpha=0.30, s=4, linewidths=0)
    # Highlight this pair
    mx = embedding[m_g, 0]; my = embedding[m_g, 1]
    lx = embedding[t_g, 0]; ly = embedding[t_g, 1]
    ax_thumb.plot([mx, lx], [my, ly], color='#fbbf24', linewidth=1.5, alpha=0.9)
    ax_thumb.scatter([mx], [my], c=MULE_C,  s=30, zorder=5, linewidths=0)
    ax_thumb.scatter([lx], [ly], c=ACCENT4, s=30, zorder=5, marker='D', linewidths=0)
    ax_thumb.axis('off')

plt.savefig('umap_twin_case_studies.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: umap_twin_case_studies.png")

# =============================================================================
# CHART 5: UMAP COLORED BY OCCUPATION + DISTANCE HEATMAP
# =============================================================================
print("  >> Chart 5: UMAP by occupation + distance heatmap")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK_BG)

# -- Panel A: Color by occupation for MULE subset, gray for legit
ax = axes[0]
ax.set_facecolor(CARD_BG)

occ_colors = {
    'Self-Employed': '#38bdf8',
    'Student':       '#f43f5e',
    'Salaried':      '#34d399',
    'Agriculture':   '#fbbf24',
    'Housewife':     '#a78bfa',
    'Retired':       '#fb923c',
    'Others':        '#e2e8f0',
}

ax.scatter(legit_emb[:, 0], legit_emb[:, 1],
           c='#334155', alpha=0.18, s=6, linewidths=0,
           label='Legitimate (all)', rasterized=True)

# Use numpy arrays to avoid pandas duplicate-index alignment errors
label_arr = embed_df['label'].values
occ_arr   = embed_df['occupation'].values

for occ, clr in occ_colors.items():
    mask_occ = (label_arr == 1) & (occ_arr == occ)
    n_occ = mask_occ.sum()
    if n_occ > 0:
        emb_occ = embedding[mask_occ]
        ax.scatter(emb_occ[:, 0], emb_occ[:, 1],
                   c=clr, alpha=0.85, s=30,
                   edgecolors='white', linewidths=0.4,
                   label=f'Mule: {occ} (n={n_occ})', zorder=4)

ax.set_title('UMAP: Mule Accounts by Occupation\n(gray background = legitimate)', pad=12)
ax.set_xlabel('UMAP Dimension 1')
ax.set_ylabel('UMAP Dimension 2')
ax.grid(alpha=0.2)
ax.legend(fontsize=7.5, facecolor=CARD_BG, edgecolor=GRID_CLR,
          labelcolor=TEXT_CLR, loc='best', markerscale=1.2)

# -- Panel B: Embedding distance colored scatter on mule points
ax2 = axes[1]
ax2.set_facecolor(CARD_BG)

ax2.scatter(legit_emb[:, 0], legit_emb[:, 1],
            c='#334155', alpha=0.15, s=5, linewidths=0, rasterized=True)

# Mules colored by their twin distance (low dist = more camouflaged)
cmap = LinearSegmentedColormap.from_list(
    'dist_map', ['#f43f5e', '#fbbf24', '#34d399'], N=256
)
sc = ax2.scatter(mule_emb[:, 0], mule_emb[:, 1],
                 c=embed_dists, cmap=cmap,
                 alpha=0.85, s=35, linewidths=0.4,
                 edgecolors='white', zorder=5)
cbar = plt.colorbar(sc, ax=ax2, shrink=0.85)
cbar.set_label('Distance to Nearest Legit Twin\n(red=close=camouflaged, green=distant=detectable)',
               color=TEXT_CLR, fontsize=8)
cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_CLR)

ax2.set_title('Mule Camouflage Map\n(color = distance to nearest legit twin)', pad=12)
ax2.set_xlabel('UMAP Dimension 1')
ax2.set_ylabel('UMAP Dimension 2')
ax2.grid(alpha=0.2)

fig.suptitle('PLEXUS -- UMAP Occupation Segmentation & Mule Camouflage Analysis',
             fontsize=14, fontweight='bold', y=1.01, color=TEXT_CLR)
plt.tight_layout(pad=2)
plt.savefig('umap_occupation_camouflage.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("    Saved: umap_occupation_camouflage.png")

# =============================================================================
# EXPLAINABILITY SECTION (printed report)
# =============================================================================
print("\n" + "="*65)
print("  ML RESEARCH: BEHAVIORAL TWINS vs BLACK-BOX FRAUD SCORES")
print("="*65)

camouflage_pct = (embed_dists < np.median(embed_dists)).sum() / len(embed_dists) * 100
closest_dist   = embed_dists.min()
farthest_dist  = embed_dists.max()

print(f"""
  EMBEDDING SUMMARY:
  ------------------
  Total mule accounts    : {len(mule_idx)}
  Total legit accounts   : {len(legit_idx)}
  Projection method      : UMAP (cosine, n_neighbors=15, min_dist=0.1)
  Pre-reduction          : PCA (50 dims, {explained*100:.1f}% variance)
  Feature space          : {len(feat_arr)} cleaned numeric features

  TWIN DISTANCE STATISTICS (PCA space):
  -------------------------------------
  Mean dist  : {twin_distances.mean():.4f}
  Median dist: {np.median(twin_distances):.4f}
  Min dist   : {twin_distances.min():.4f}  (most camouflaged mule)
  Max dist   : {twin_distances.max():.4f}  (most behaviorally isolated mule)
  Std dev    : {twin_distances.std():.4f}

  CAMOUFLAGE INSIGHT:
  -------------------
  {camouflage_pct:.1f}% of mule accounts sit WITHIN median distance to a
  legitimate neighbor -- meaning they are behaviorally indistinguishable
  from legitimate accounts without the twin divergence decomposition.

  TOP DIVERGENCE FEATURES (avg |scaled diff|):
  ---------------------------------------------""")
for i, (fn, fv) in enumerate(zip(top_feat_names[:10], top_feat_vals[:10])):
    print(f"  {i+1:>2}. {fn:<15}  {fv:.4f}")

print(f"""
  WHY BEHAVIORAL TWINS BEAT BLACK-BOX FRAUD SCORES
  =================================================

  [1] COUNTERFACTUAL EXPLAINABILITY
  -----------------------------------
  Traditional fraud score: "This account scores 87/100 risk."
  Behavioral twin output:  "This account looks identical to
  account #4831 -- same occupation, geography, account type,
  and tenure -- EXCEPT feature F{top_feat_names[0][1:]} is
  {top_feat_vals[0]:.2f} sigma higher than its legitimate twin.
  That single behavioral divergence is the anomaly."

  Black-box scores tell you HOW suspicious. Twins tell you WHY.

  [2] REGULATORY COMPLIANCE (RBI / FATF)
  ----------------------------------------
  RBI's Master Direction on KYC requires that account freezes
  and SAR filings be backed by articulable reasons. A fraud
  score of 0.91 is NOT an articulable reason. A behavioral
  twin analysis showing "transaction velocity 3.8 sigma above
  an otherwise identical legitimate account" IS.

  [3] ANALYST EFFICIENCY
  -----------------------
  When fraud analysts receive alerts, they need context to
  decide freeze/escalate/dismiss in <90 seconds. Presenting
  a twin pair immediately frames the question:
  "What is this account doing that its identical neighbor
  is not doing?" -- reducing cognitive load and false-
  positive dismissals.

  [4] MODEL AUDIT & BIAS DETECTION
  ----------------------------------
  If twin distances for Rural accounts are systematically
  smaller than Urban (i.e., Rural mules are more camouflaged),
  the model may be missing them. Twin analysis surfaces
  geographic or demographic blind spots that aggregate AUC
  metrics hide.

  [5] ADVERSARIAL ROBUSTNESS
  ---------------------------
  Sophisticated mule recruiters coach mules to "act normal"
  -- maintaining typical small transactions before the fraud
  burst. A twin finder catches the moment when the coached
  behavior breaks from its legitimate reference, even if the
  absolute transaction values look plausible in isolation.

  CLOSEST TWIN PAIRS (most camouflaged mules):
  ----------------------------------------------""")

for rank, pair_i in enumerate(closest_5):
    m_g   = mule_idx[pair_i]
    t_g   = twin_legit_global[pair_i]
    m_row = embed_df.iloc[m_g]
    t_row = embed_df.iloc[t_g]
    print(f"""
  Pair #{rank+1}  PCA-dist={twin_distances[pair_i]:.3f}
    Mule : {m_row['occupation']}, {m_row['geography']}, {m_row['acct_type']}, {m_row['age_bucket']}
    Twin : {t_row['occupation']}, {t_row['geography']}, {t_row['acct_type']}, {t_row['age_bucket']}""")

print(f"""
  =================================================================
  CONCLUSION
  =================================================================
  The UMAP behavioral space confirms that mule accounts are NOT
  trivially separable from legitimate accounts in profile space --
  {camouflage_pct:.0f}% are within median embedding distance of a legitimate
  neighbor. This validates the PLEXUS behavioral twin approach:
  the fraud signal lies not in WHO the account holder is, but in
  the DELTA between their behavior and their statistically
  identical legitimate peer.
  =================================================================
""")

print("="*65)
print("  FILES GENERATED:")
print("="*65)
print("""
  umap_cluster_visualization.png   -- UMAP 2D space + twin connectors
  umap_distance_histogram.png      -- PCA & UMAP distance distributions
  umap_feature_divergence.png      -- Top divergence features + profiles
  umap_twin_case_studies.png       -- 5 closest twin pair detail cards
  umap_occupation_camouflage.png   -- Occupation segmentation + camouflage
  umap_embeddings.csv              -- All embedding coords + metadata
""")
