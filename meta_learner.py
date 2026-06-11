import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve, precision_recall_curve
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  PLEXUS -- META-LEARNER RISK INDICATOR (MRI) PIPELINE")
print("=" * 65)

# =============================================================================
# 1. LOAD DATA & ENGINEER BASE FEATURES
# =============================================================================
print("\n>> 1. Loading data...")
df = pd.read_csv('DataSet_clean.csv')

LABEL_COL = 'F3910'
CAT_COLS = ['F2230', 'F3886', 'F3888', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']

y = df[LABEL_COL].fillna(0).astype(int)

# Extract date to compute account age for velocity
dates = pd.to_datetime(df['F3888'], errors='coerce', dayfirst=False)
snap = pd.Timestamp('2025-10-01')
acct_age_days = (snap - dates).dt.days.clip(lower=1).fillna(365) # fallback to 1 year

drop_cols = CAT_COLS + [LABEL_COL, 'Unnamed: 0']
X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
X_raw = X_raw.select_dtypes(include=[np.number])

var_mask = X_raw.var() > 0
X_raw = X_raw.loc[:, var_mask]
X_filled = X_raw.fillna(X_raw.median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filled)

# =============================================================================
# 2. SUB-MODEL 1: VELOCITY SCORE
# =============================================================================
print("\n>> 2. Computing Proxy Velocity Score...")
# Sum of top 50 numerical features (proxy for transaction volume/amounts)
vol_proxy = np.abs(X_filled.iloc[:, :50]).sum(axis=1)
# Velocity = Volume / Account Age
velocity_score = (vol_proxy / acct_age_days).values

# Normalize velocity score to 0-1 range to handle extreme outliers
v_scaler = StandardScaler()
velocity_score_scaled = v_scaler.fit_transform(velocity_score.reshape(-1, 1)).ravel()

# =============================================================================
# 3. SUB-MODEL 2: ISOLATION FOREST SCORE
# =============================================================================
print("\n>> 3. Training Isolation Forest...")
iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
iso.fit(X_scaled)
# IF returns negative scores for anomalies, positive for normal. 
# We invert it so higher = more anomalous.
if_score = -iso.score_samples(X_scaled)

# =============================================================================
# 4. SUB-MODEL 3: VAE ANOMALY SCORE
# =============================================================================
print("\n>> 4. Training Variational Autoencoder (PyTorch)...")
input_dim = X_scaled.shape[1]
latent_dim = 16

class SimpleVAE(nn.Module):
    def __init__(self, in_features, latent_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, latent_size * 2) # mean and logvar
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 64),
            nn.ReLU(),
            nn.Linear(64, in_features)
        )
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def forward(self, x):
        enc_out = self.encoder(x)
        mu = enc_out[:, :latent_dim]
        logvar = enc_out[:, latent_dim:]
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

def vae_loss(recon_x, x, mu, logvar):
    BCE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vae = SimpleVAE(input_dim, latent_dim).to(device)
optimizer = optim.Adam(vae.parameters(), lr=1e-3)

X_tensor = torch.FloatTensor(X_scaled)
dataset = TensorDataset(X_tensor)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

vae.train()
for epoch in range(10): # Quick train for demonstration
    total_loss = 0
    for batch in dataloader:
        batch_x = batch[0].to(device)
        optimizer.zero_grad()
        recon, mu, logvar = vae(batch_x)
        loss = vae_loss(recon, batch_x, mu, logvar)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
print(f"  VAE final epoch loss: {total_loss/len(dataloader.dataset):.4f}")

# Extract VAE Anomaly Score (Reconstruction Error)
vae.eval()
with torch.no_grad():
    X_device = X_tensor.to(device)
    recon, _, _ = vae(X_device)
    mse = torch.mean((X_device - recon)**2, dim=1).cpu().numpy()
vae_score = mse

# =============================================================================
# 5. META-LEARNER (MRI SCORE)
# =============================================================================
print("\n>> 5. Training XGBoost Meta-Learner...")
# Construct Meta-Features
meta_features = np.column_stack([velocity_score_scaled, if_score, vae_score])

# Split into train/test for meta-learner
X_train, X_test, y_train, y_test = train_test_split(meta_features, y.values, test_size=0.3, random_state=42, stratify=y.values)

meta_clf = xgb.XGBClassifier(
    n_estimators=100, 
    learning_rate=0.05, 
    max_depth=4, 
    eval_metric='logloss',
    random_state=42
)
meta_clf.fit(X_train, y_train)

# Generate final MRI Score (Probabilities) for the entire dataset
mri_score = meta_clf.predict_proba(meta_features)[:, 1]

auc = roc_auc_score(y.values, mri_score)
print(f"  Overall Meta-Learner AUC: {auc:.4f}")

# Feature importance of the sub-models
importances = meta_clf.feature_importances_
print("\n>> Sub-Model Importances:")
print(f"  Velocity Score : {importances[0]:.4f}")
print(f"  Isolation Forest: {importances[1]:.4f}")
print(f"  VAE Anomaly    : {importances[2]:.4f}")

# =============================================================================
# 6. GENERATE VISUALIZATIONS
# =============================================================================
print("\n>> 6. Generating Visualizations...")

plt.style.use('default')
sns.set_style('whitegrid')
DARK_BG   = 'white'
CARD_BG   = 'white'
TEXT_CLR  = 'black'

# A) Score Distribution Graph
plt.figure(figsize=(10, 6), facecolor=DARK_BG)
ax = plt.gca()
ax.set_facecolor(CARD_BG)
sns.kdeplot(mri_score[y == 0], fill=True, color='#38bdf8', label='Legitimate')
sns.kdeplot(mri_score[y == 1], fill=True, color='#f43f5e', label='Mule')
plt.title('Meta Risk Indicator (MRI) Score Distribution', color=TEXT_CLR, fontsize=14)
plt.xlabel('Predicted Fraud Probability (MRI)', color=TEXT_CLR)
plt.ylabel('Density', color=TEXT_CLR)
plt.legend()
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/score_distribution.png', dpi=150)
plt.close()

# B) Risk Bucket Segmentation
# Define buckets: Low (0-0.2), Medium (0.2-0.6), High (0.6-1.0)
bins = [0, 0.2, 0.6, 1.0]
labels = ['Low Risk', 'Medium Risk', 'High Risk']
risk_buckets = pd.cut(mri_score, bins=bins, labels=labels, include_lowest=True)

bucket_stats = pd.DataFrame({'Bucket': risk_buckets, 'Label': y.values})
grouped = bucket_stats.groupby('Bucket').agg(
    Count=('Label', 'count'),
    Mules=('Label', 'sum')
).reset_index()
grouped['Fraud_Rate'] = grouped['Mules'] / grouped['Count'] * 100

plt.figure(figsize=(10, 6), facecolor=DARK_BG)
ax = plt.gca()
ax.set_facecolor(CARD_BG)
x = np.arange(len(labels))
width = 0.4

ax.bar(x, grouped['Count'], width, color='#38bdf8', label='Total Accounts')
ax2 = ax.twinx()
ax2.plot(x, grouped['Fraud_Rate'], color='#f43f5e', marker='o', linewidth=2, markersize=8, label='Fraud Rate (%)')

ax.set_xticks(x)
ax.set_xticklabels(labels, color=TEXT_CLR)
ax.set_ylabel('Total Accounts', color=TEXT_CLR)
ax2.set_ylabel('Fraud Rate (%)', color=TEXT_CLR)
ax.tick_params(colors=TEXT_CLR)
ax2.tick_params(colors=TEXT_CLR)
plt.title('Risk Bucket Segmentation', color=TEXT_CLR, fontsize=14)

lines, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines + lines2, labels1 + labels2, loc='upper left')

plt.tight_layout()
plt.savefig('Outputs_Light_Mode/risk_buckets.png', dpi=150)
plt.close()

# C) Calibration Curve
test_probs = meta_clf.predict_proba(X_test)[:, 1]
fraction_of_positives, mean_predicted_value = calibration_curve(y_test, test_probs, n_bins=10)

plt.figure(figsize=(8, 8), facecolor=DARK_BG)
ax = plt.gca()
ax.set_facecolor(CARD_BG)
plt.plot(mean_predicted_value, fraction_of_positives, "s-", color='#f43f5e', label="Meta-Learner MRI")
plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated", color='#a78bfa')
plt.ylabel("Fraction of positives", color=TEXT_CLR)
plt.xlabel("Mean predicted probability", color=TEXT_CLR)
plt.title('Calibration Curve (Reliability Diagram)', color=TEXT_CLR, fontsize=14)
plt.legend(loc="lower right")
ax.tick_params(colors=TEXT_CLR)
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/calibration_curve.png', dpi=150)
plt.close()

# D) Fraud Probability Histogram
plt.figure(figsize=(10, 6), facecolor=DARK_BG)
ax = plt.gca()
ax.set_facecolor(CARD_BG)
plt.hist(mri_score, bins=50, color='#a78bfa', edgecolor='black', alpha=0.8)
plt.title('Fraud Probability (MRI) Histogram', color=TEXT_CLR, fontsize=14)
plt.xlabel('Meta Risk Indicator (MRI)', color=TEXT_CLR)
plt.ylabel('Frequency', color=TEXT_CLR)
ax.tick_params(colors=TEXT_CLR)
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/fraud_probability_histogram.png', dpi=150)
plt.close()

print("\n>> DONE. Outputs saved successfully.")
