import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import networkx.algorithms.community as nx_comm
import random
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.style.use('default')

print("=" * 65)
print("  PLEXUS -- MULE SIMILARITY GRAPH ANALYSIS (k=5)")
print("=" * 65)

# 1. Load Data & Preprocess (similar to umap_twin_analysis.py)
print("\n>> Loading dataset and engineering features...")
df = pd.read_csv('DataSet_clean.csv')

LABEL_COL    = 'F3910'
CAT_COLS = ['F2230', 'F3886', 'F3888', 'F3889', 'F3890', 'F3891', 'F3892', 'F3893']

y = df[LABEL_COL].fillna(0).astype(int)
print(f"  Mules: {y.sum()} | Legit: {(y==0).sum()}")

# Drop categoricals for raw numeric processing
drop_cols = CAT_COLS + [LABEL_COL, 'Unnamed: 0']
X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
X_raw = X_raw.select_dtypes(include=[np.number])

var_mask = X_raw.var() > 0
X_raw = X_raw.loc[:, var_mask]
X_filled = X_raw.fillna(X_raw.median())

print("\n>> Standardizing + PCA pre-reduction (->50 dims) for stable cosine similarity...")
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_filled)

N_PCA = min(50, X_scaled.shape[1], X_scaled.shape[0] - 1)
pca   = PCA(n_components=N_PCA, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"  PCA embedding shape: {X_pca.shape}")

# 2. Build Similarity Graph
print("\n>> Building k-NN graph (k=5, cosine similarity)...")
k = 5
nn = NearestNeighbors(n_neighbors=k+1, metric='cosine', n_jobs=-1)
nn.fit(X_pca)
distances, indices = nn.kneighbors(X_pca)

# The first column is the node itself (distance 0), so we take 1:
neighbor_indices = indices[:, 1:]

# Create networkx directed graph
G = nx.DiGraph()
G.add_nodes_from(range(len(y)))

edges = []
for i in range(len(y)):
    for nbr in neighbor_indices[i]:
        edges.append((i, nbr))
        
G.add_edges_from(edges)
print(f"  Graph created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Add attributes
nx.set_node_attributes(G, dict(enumerate(y.values)), 'label')

# 3. Analyze Graph Metrics
print("\n>> Analyzing Graph Metrics...")

# Helper to compute average neighbors
def compute_neighbor_stats(graph, labels):
    mule_neighbors_for_mule = []
    legit_neighbors_for_mule = []
    
    mule_neighbors_for_legit = []
    legit_neighbors_for_legit = []

    for node in graph.nodes():
        neighbors = list(graph.successors(node))
        if len(neighbors) == 0:
            continue
            
        mule_count = sum([1 for n in neighbors if labels[n] == 1])
        legit_count = len(neighbors) - mule_count
        
        if labels[node] == 1:
            mule_neighbors_for_mule.append(mule_count)
            legit_neighbors_for_mule.append(legit_count)
        else:
            mule_neighbors_for_legit.append(mule_count)
            legit_neighbors_for_legit.append(legit_count)
            
    return (
        np.mean(mule_neighbors_for_mule) if mule_neighbors_for_mule else 0,
        np.mean(legit_neighbors_for_mule) if legit_neighbors_for_mule else 0,
        np.mean(mule_neighbors_for_legit) if mule_neighbors_for_legit else 0,
        np.mean(legit_neighbors_for_legit) if legit_neighbors_for_legit else 0
    )

avg_m_m, avg_l_m, avg_m_l, avg_l_l = compute_neighbor_stats(G, y.values)

print(f"  [Mule Nodes] Average Mule Neighbors: {avg_m_m:.2f}")
print(f"  [Mule Nodes] Average Legit Neighbors: {avg_l_m:.2f}")
print(f"  [Legit Nodes] Average Mule Neighbors: {avg_m_l:.2f}")
print(f"  [Legit Nodes] Average Legit Neighbors: {avg_l_l:.2f}")

# Convert to undirected for clustering coefficient & community detection
G_undirected = G.to_undirected()

# Clustering Coefficient
clustering_coeff = nx.average_clustering(G_undirected)
print(f"  Average Clustering Coefficient: {clustering_coeff:.4f}")

# Connected Components
cc = nx.number_weakly_connected_components(G)
print(f"  Number of Connected Components: {cc}")

# 4. Random Baseline Comparison
print("\n>> Generating Random Baseline Graph...")
# Generate a random directed regular graph where each node has out-degree k=5
G_rand = nx.DiGraph()
G_rand.add_nodes_from(range(len(y)))

all_nodes = list(range(len(y)))
rand_edges = []
for i in range(len(y)):
    targets = random.sample(all_nodes, k)
    for t in targets:
        # avoid self-loops
        while t == i:
            t = random.choice(all_nodes)
        rand_edges.append((i, t))
G_rand.add_edges_from(rand_edges)

rand_avg_m_m, rand_avg_l_m, rand_avg_m_l, rand_avg_l_l = compute_neighbor_stats(G_rand, y.values)

print(f"  [Random Baseline] Average Mule Neighbors for Mules: {rand_avg_m_m:.4f}")

amplification_factor = avg_m_m / rand_avg_m_m if rand_avg_m_m > 0 else 0
print(f"\n>> GRAPH AMPLIFICATION FACTOR: {amplification_factor:.2f}x")

# 5. Community Detection
print("\n>> Running Community Detection (Louvain)...")
communities = nx_comm.louvain_communities(G_undirected, seed=42)
num_communities = len(communities)
print(f"  Detected {num_communities} communities.")

with open('community_detection_output.txt', 'w') as f:
    f.write("COMMUNITY DETECTION SUMMARY\n")
    f.write("===========================\n")
    f.write(f"Total Communities Detected: {num_communities}\n\n")
    
    # Analyze the top 10 largest communities
    comm_sizes = sorted([(i, len(c), c) for i, c in enumerate(communities)], key=lambda x: x[1], reverse=True)
    for i, size, nodes in comm_sizes[:10]:
        mule_count = sum([1 for n in nodes if y.values[n] == 1])
        mule_rate = mule_count / size * 100
        f.write(f"Community {i+1}: Size {size} | Mules {mule_count} ({mule_rate:.1f}%)\n")

# 6. Visualizations
print("\n>> Generating Visualizations...")

# 6a. Network Graph Visualization
print("  Drawing network_graph.png...")
# Sample subgraph to avoid hairball
mule_nodes = [n for n in G.nodes if y.values[n] == 1]
# Get mules and their immediate neighbors
subgraph_nodes = set(mule_nodes)
for m in mule_nodes:
    subgraph_nodes.update(G.successors(m))

# If too large, sample further
MAX_NODES = 800
if len(subgraph_nodes) > MAX_NODES:
    subgraph_nodes = set(random.sample(mule_nodes, min(len(mule_nodes), int(MAX_NODES/2))))
    for n in list(subgraph_nodes):
        subgraph_nodes.update(list(G.successors(n))[:2]) # take 2 neighbors

H = G.subgraph(subgraph_nodes)

plt.figure(figsize=(12, 12))
pos = nx.spring_layout(H, k=0.15, iterations=20, seed=42)

colors = ['#f43f5e' if y.values[n] == 1 else '#38bdf8' for n in H.nodes()]
sizes = [40 if y.values[n] == 1 else 15 for n in H.nodes()]

nx.draw_networkx_nodes(H, pos, node_color=colors, node_size=sizes, alpha=0.8, edgecolors='black', linewidths=0.5)
nx.draw_networkx_edges(H, pos, alpha=0.1, edge_color='gray', arrows=False)

plt.title('Similarity Graph (Mules and Neighbors Subgraph)', color='black', fontsize=16)
plt.axis('off')
plt.tight_layout()
plt.savefig('Outputs_Light_Mode/network_graph.png', dpi=150)
plt.close()

# 6b. Mule Cluster Heatmap
print("  Drawing mule_cluster_heatmap.png...")
# Compute pairwise cosine similarity only among mules to see clusters
if len(mule_nodes) > 0:
    mule_idx = np.array(mule_nodes)
    X_mules = X_pca[mule_idx]
    
    sim_matrix = cosine_similarity(X_mules)
    
    # Sort mules by first principal component of similarities (simple 1D ordering)
    if len(mule_nodes) > 1:
        pca_1d = PCA(n_components=1)
        ordering = np.argsort(pca_1d.fit_transform(sim_matrix).ravel())
        sim_matrix_sorted = sim_matrix[ordering, :][:, ordering]
    else:
        sim_matrix_sorted = sim_matrix
        
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    sns.heatmap(sim_matrix_sorted, cmap='rocket_r', cbar_kws={'label': 'Cosine Similarity'}, ax=ax)
    ax.set_title('Mule Cluster Heatmap (Pairwise Similarity)', color='black', fontsize=14)
    ax.set_xlabel('Mule Index (sorted)')
    ax.set_ylabel('Mule Index (sorted)')
    ax.tick_params(colors='black')
    ax.yaxis.label.set_color('black')
    ax.xaxis.label.set_color('black')
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color='black')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='black')
    cbar.set_label('Cosine Similarity', color='black')
    
    plt.tight_layout()
    plt.savefig('Outputs_Light_Mode/mule_cluster_heatmap.png', dpi=150)
    plt.close()
else:
    print("  No mules found, skipping heatmap.")

print("\n>> DONE.")
