"""
PLEXUS COMPASS — Full Pipeline
Stage 1: Baseline XGBoost (get real AUC numbers)
Stage 2: UMAP Behavioral Embedding
Stage 3: Contrastive Twin Finder
Stage 4: Graph Rechecker

Run: pip install pandas numpy scikit-learn xgboost umap-learn faiss-cpu matplotlib seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("Loading clean dataset...")
df = pd.read_csv("DataSet_clean.csv")
print(f"Shape: {df.shape}")

# ── CONFIG ────────────────────────────────────────────────────────────────────
LABEL_COL = "F3910"          # Primary mule label (5.29% positive rate)
BACKUP_LABELS = ["F1012", "F941", "F3906", "F3901"]  # Cross-validation labels
DATE_COL = "F3888"
ACCOUNT_TYPE_COL = "F3886"
AGE_BUCKET_COL = "F3889"
GEOGRAPHY_COL = "F3890"
OCCUPATION_COL = "F3891"
GENDER_COL = "F3892"
SEGMENT_COL = "F3893"

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: FEATURE ENGINEERING ON KNOWN COLUMNS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 1: FEATURE ENGINEERING")
print("="*60)

# Parse dual dates from F3888
# Values like '8-1-2011' = account opening date
# Values like '9-19-2025' = recent activity snapshot date
def parse_account_dates(df, date_col):
    dates = pd.to_datetime(df[date_col], errors='coerce', dayfirst=False)
    df['account_open_year'] = dates.dt.year
    df['account_open_month'] = dates.dt.month
    # Accounts opened before 2020 are "established", after 2023 are "new"
    df['is_new_account'] = (dates.dt.year >= 2023).astype(int)
    df['is_established'] = (dates.dt.year < 2020).astype(int)
    # Days since opening (relative to Oct 2025 snapshot)
    snapshot_date = pd.Timestamp('2025-10-01')
    df['account_age_days'] = (snapshot_date - dates).dt.days
    df['account_age_days'] = df['account_age_days'].clip(lower=0)
    return df

df = parse_account_dates(df, DATE_COL)
print(f"  Date features created")

# Encode categorical features
cat_mappings = {
    ACCOUNT_TYPE_COL: {'Savings': 0, 'Current': 1, 'MSME Micro': 2, 'MSME Small': 3, 'Staff Loans': 4},
    AGE_BUCKET_COL:   {'G365D': 4, 'L365D': 3, 'L180D': 2, 'L90D': 1, 'L7D': 0},  # ordered by age
    GEOGRAPHY_COL:    {'U': 3, 'SU': 2, 'R': 1, 'M': 0},
    OCCUPATION_COL:   {'salaried': 0, 'agriculture': 1, 'housewife': 2, 'student': 3, 'selfemployed': 4},
    GENDER_COL:       {'M': 0, 'F': 1, 'O': 2},
    SEGMENT_COL:      {'RETAIL': 0, 'CORPORATE': 1},
}

for col, mapping in cat_mappings.items():
    if col in df.columns:
        df[f'{col}_enc'] = df[col].map(mapping).fillna(-1)
        print(f"  Encoded {col}")

# Recruitment risk heuristic (our unique insight)
# High-risk profile: new account + student/selfemployed + L7D age bucket + savings
df['recruitment_risk_score'] = (
    df['is_new_account'] * 2 +
    (df.get(f'{AGE_BUCKET_COL}_enc', pd.Series(0, index=df.index)) <= 1).astype(int) * 3 +
    (df.get(f'{OCCUPATION_COL}_enc', pd.Series(0, index=df.index)) >= 3).astype(int) * 2 +
    (df.get(f'{ACCOUNT_TYPE_COL}_enc', pd.Series(0, index=df.index)) == 0).astype(int)
)
print(f"  Recruitment risk score created")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: PREPARE FEATURES & LABEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 2: PREPARE FEATURES")
print("="*60)

# Drop non-feature columns
drop_cols = ['Unnamed: 0', DATE_COL, ACCOUNT_TYPE_COL, AGE_BUCKET_COL,
             GEOGRAPHY_COL, OCCUPATION_COL, GENDER_COL, SEGMENT_COL, 'F2230']

# Get label
if LABEL_COL not in df.columns:
    print(f"  ⚠️  {LABEL_COL} not found, trying backup labels...")
    for bl in BACKUP_LABELS:
        if bl in df.columns:
            LABEL_COL = bl
            print(f"  Using backup label: {LABEL_COL}")
            break

y = df[LABEL_COL].fillna(0).astype(int)
print(f"  Label: {LABEL_COL} | Positives: {y.sum()} ({y.mean()*100:.2f}%)")

# Feature matrix — numeric only, drop label and all other F39xx organizer columns
organizer_cols = [c for c in df.columns if c.startswith('F39')]
exclude = drop_cols + organizer_cols + [LABEL_COL]
X = df.drop(columns=[c for c in exclude if c in df.columns], errors='ignore')
X = X.select_dtypes(include=[np.number])
X = X.fillna(X.median())

print(f"  Feature matrix: {X.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: XGBOOST BASELINE (Real AUC Numbers)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 3: XGBOOST BASELINE")
print("="*60)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

scale_pos = (y == 0).sum() / (y == 1).sum()
print(f"  Class imbalance ratio: {scale_pos:.1f}:1")

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='auc',
    verbosity=0,
    use_label_encoder=False
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_scores = cross_val_score(xgb_model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)

print(f"\n  ✅ XGBoost 5-Fold CV AUC Scores: {auc_scores.round(4)}")
print(f"  ✅ Mean AUC: {auc_scores.mean():.4f} ± {auc_scores.std():.4f}")

# Full fit for further use
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      stratify=y, random_state=42)
xgb_model.fit(X_train, y_train)
y_prob = xgb_model.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, y_prob)
print(f"  ✅ Test AUC: {test_auc:.4f}")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='#2563eb', lw=2, label=f'XGBoost (AUC = {test_auc:.3f})')
plt.plot([0,1],[0,1],'--', color='gray', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('PLEXUS — ROC Curve (XGBoost Baseline)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150)
plt.close()
print(f"  Saved: roc_curve.png")

# Top features
feat_importance = pd.Series(xgb_model.feature_importances_, index=X.columns)
top_features = feat_importance.nlargest(20)
print(f"\n  Top 10 Features:")
for f, v in top_features.head(10).items():
    print(f"    {f}: {v:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: UMAP BEHAVIORAL EMBEDDING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 4: UMAP BEHAVIORAL EMBEDDING")
print("="*60)

try:
    import umap
    scaler = StandardScaler()

    # Use top features for UMAP (faster, cleaner)
    top_feat_cols = top_features.index.tolist()
    # Add our engineered features
    eng_features = ['recruitment_risk_score', 'account_age_days', 'is_new_account']
    eng_features = [f for f in eng_features if f in X.columns]
    umap_features = list(set(top_feat_cols + eng_features))[:50]

    X_umap_input = scaler.fit_transform(X[umap_features].fillna(0))

    print("  Running UMAP (this takes ~60 seconds)...")
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        random_state=42, metric='cosine')
    embedding = reducer.fit_transform(X_umap_input)

    # Save embedding
    embed_df = pd.DataFrame(embedding, columns=['UMAP_1', 'UMAP_2'])
    embed_df['label'] = y.values
    embed_df['mule_prob'] = xgb_model.predict_proba(X)[:,1]
    embed_df.to_csv('umap_embeddings.csv', index=False)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: By label
    colors = {0: '#94a3b8', 1: '#ef4444'}
    for label_val, color in colors.items():
        mask = embed_df['label'] == label_val
        axes[0].scatter(embedding[mask, 0], embedding[mask, 1],
                       c=color, alpha=0.4, s=8,
                       label='Mule' if label_val == 1 else 'Legitimate')
    axes[0].set_title('PLEXUS — Account Behavioral Space\n(Red = Mule Accounts)')
    axes[0].legend()
    axes[0].set_xlabel('UMAP Dimension 1')
    axes[0].set_ylabel('UMAP Dimension 2')

    # Plot 2: By mule probability
    sc = axes[1].scatter(embedding[:, 0], embedding[:, 1],
                         c=embed_df['mule_prob'], cmap='RdYlGn_r',
                         alpha=0.5, s=8)
    plt.colorbar(sc, ax=axes[1], label='Mule Probability')
    axes[1].set_title('PLEXUS — Mule Risk Heatmap')
    axes[1].set_xlabel('UMAP Dimension 1')
    axes[1].set_ylabel('UMAP Dimension 2')

    plt.tight_layout()
    plt.savefig('umap_behavioral_space.png', dpi=150)
    plt.close()
    print(f"  ✅ UMAP complete. Saved: umap_behavioral_space.png")

except ImportError:
    print("  ⚠️  umap-learn not installed. Run: pip install umap-learn")
    embedding = None

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: CONTRASTIVE TWIN FINDER
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 5: CONTRASTIVE BEHAVIORAL TWINS")
print("="*60)

try:
    import faiss

    scaler2 = StandardScaler()
    X_scaled = scaler2.fit_transform(X[umap_features].fillna(0)).astype('float32')

    # Build FAISS index
    index = faiss.IndexFlatL2(X_scaled.shape[1])
    index.add(X_scaled)

    # For each mule account, find its nearest legitimate twin
    mule_indices = np.where(y.values == 1)[0]
    legit_indices = np.where(y.values == 0)[0]

    # Search top 5 neighbors for each mule
    D, I = index.search(X_scaled[mule_indices], 6)  # 6 because first result is self

    twins = []
    for i, mule_idx in enumerate(mule_indices[:5]):  # Show 5 examples
        neighbors = I[i][1:]  # skip self
        # Find first legitimate neighbor
        legit_twin = next((n for n in neighbors if y.values[n] == 0), None)
        if legit_twin is not None:
            dist = D[i][list(neighbors).index(legit_twin) + 1]
            twins.append({
                'mule_account': mule_idx,
                'twin_account': legit_twin,
                'distance': dist,
                'mule_prob': embed_df['mule_prob'].iloc[mule_idx] if embedding is not None else 'N/A'
            })

    print(f"\n  Sample Behavioral Twin Pairs:")
    print(f"  {'Mule Acct':<12} {'Twin Acct':<12} {'Distance':<12} {'Mule Prob'}")
    print(f"  {'-'*50}")
    for t in twins:
        print(f"  {t['mule_account']:<12} {t['twin_account']:<12} {t['distance']:<12.3f} {t['mule_prob']:.3f}" if isinstance(t['mule_prob'], float) else f"  {t['mule_account']:<12} {t['twin_account']:<12} {t['distance']:<12.3f} N/A")

    # Show feature divergence for first pair
    if twins:
        m_idx = twins[0]['mule_account']
        t_idx = twins[0]['twin_account']
        mule_row = X.iloc[m_idx][top_feat_cols[:10]]
        twin_row = X.iloc[t_idx][top_feat_cols[:10]]
        divergence = (mule_row - twin_row).abs().sort_values(ascending=False)
        print(f"\n  Top Feature Divergences (Mule #{m_idx} vs Twin #{t_idx}):")
        for feat, val in divergence.head(5).items():
            print(f"    {feat}: divergence = {val:.3f}")

    print(f"\n  ✅ Twin finder complete")

except ImportError:
    print("  ⚠️  faiss-cpu not installed. Run: pip install faiss-cpu")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: RECRUITMENT SIGNAL ANALYSIS (The Unique Insight)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 6: RECRUITMENT SIGNAL ANALYSIS")
print("="*60)

# Cross-tab: mule rate by account age bucket
if AGE_BUCKET_COL in df.columns:
    df['is_mule'] = y.values
    age_mule = df.groupby(AGE_BUCKET_COL)['is_mule'].agg(['sum', 'count', 'mean'])
    age_mule['mule_rate_%'] = (age_mule['mean'] * 100).round(2)
    age_mule = age_mule.sort_values('mule_rate_%', ascending=False)
    print(f"\n  Mule Rate by Account Age:")
    print(age_mule[['sum', 'count', 'mule_rate_%']].to_string())

# Cross-tab: mule rate by occupation
if OCCUPATION_COL in df.columns:
    occ_mule = df.groupby(OCCUPATION_COL)['is_mule'].agg(['sum', 'count', 'mean'])
    occ_mule['mule_rate_%'] = (occ_mule['mean'] * 100).round(2)
    occ_mule = occ_mule.sort_values('mule_rate_%', ascending=False)
    print(f"\n  Mule Rate by Occupation:")
    print(occ_mule[['sum', 'count', 'mule_rate_%']].to_string())

# Cross-tab: mule rate by account type
if ACCOUNT_TYPE_COL in df.columns:
    acct_mule = df.groupby(ACCOUNT_TYPE_COL)['is_mule'].agg(['sum', 'count', 'mean'])
    acct_mule['mule_rate_%'] = (acct_mule['mean'] * 100).round(2)
    acct_mule = acct_mule.sort_values('mule_rate_%', ascending=False)
    print(f"\n  Mule Rate by Account Type:")
    print(acct_mule[['sum', 'count', 'mule_rate_%']].to_string())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: GRAPH RECHECKER (k-NN similarity graph)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SECTION 7: GRAPH RECHECKER STATS")
print("="*60)

try:
    from sklearn.neighbors import kneighbors_graph
    from scipy import sparse

    # Build k-NN graph on top features
    print("  Building k-NN similarity graph (k=5)...")
    X_graph = scaler.transform(X[umap_features].fillna(0)) if embedding is not None else StandardScaler().fit_transform(X[top_feat_cols[:20]].fillna(0))
    knn_graph = kneighbors_graph(X_graph, n_neighbors=5, mode='connectivity', include_self=False)

    # Check mule clustering
    knn_dense = knn_graph.toarray()
    mule_mask = y.values == 1

    # For each mule, how many of its 5 neighbors are also mules?
    mule_neighbor_counts = []
    for idx in np.where(mule_mask)[0]:
        neighbors = np.where(knn_dense[idx] == 1)[0]
        mule_neighbors = sum(mule_mask[n] for n in neighbors)
        mule_neighbor_counts.append(mule_neighbors)

    avg_mule_neighbors = np.mean(mule_neighbor_counts)
    expected_random = 5 * y.mean()  # expected if random

    print(f"\n  Graph Rechecker Results:")
    print(f"  Avg mule neighbors per mule account : {avg_mule_neighbors:.3f}")
    print(f"  Expected if random distribution      : {expected_random:.3f}")
    print(f"  Clustering factor                    : {avg_mule_neighbors/expected_random:.1f}x")
    print(f"\n  ✅ Mule accounts cluster {avg_mule_neighbors/expected_random:.1f}x more than random")
    print(f"     This validates the graph rechecker — mules are structurally connected")

except Exception as e:
    print(f"  Graph error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("✅ COMPASS PIPELINE COMPLETE — PASTE RESULTS TO CLAUDE")
print("="*60)
print(f"""
Files generated:
  roc_curve.png              — XGBoost ROC curve for document
  umap_behavioral_space.png  — Account behavioral embedding (if UMAP ran)
  umap_embeddings.csv        — Embedding coordinates + labels

Key numbers for your document:
  XGBoost CV AUC  : {auc_scores.mean():.4f} ± {auc_scores.std():.4f}
  XGBoost Test AUC: {test_auc:.4f}
  Label used      : {LABEL_COL} ({y.mean()*100:.2f}% positive rate)
  Features used   : {X.shape[1]}
  Accounts        : {X.shape[0]}
""")
