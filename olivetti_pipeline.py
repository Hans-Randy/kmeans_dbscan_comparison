# olivetti_pipeline.py
# End-to-end workflow for Olivetti Faces:
# - Load data, visualize samples
# - Stratified train/val/test split + distribution plot
# - PCA (99% variance), report n_components
# - KMeans model selection via silhouette
# - Cluster visualizations + observations
# - Classifier with k-fold CV on PCA data
# - KMeans .transform() distance features + classifier
# - DBSCAN sweep + visualization + rationale
#
# Outputs: ./outputs/*.png and analysis_report.md

import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, accuracy_score
from sklearn.svm import SVC
from collections import Counter
from datetime import datetime
rng = np.random.RandomState(48)


# Utility helpers
def ensure_dir(path="outputs"):
    os.makedirs(path, exist_ok=True)
    return path

def plot_faces_grid(images, h, w, titles=None, n_cols=10, savepath=None, suptitle=None):
    n_images = len(images)
    n_rows = int(np.ceil(n_images / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.4*n_cols, 1.6*n_rows))
    axes = np.atleast_2d(axes)
    for idx in range(n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        ax.axis("off")
        if idx < n_images:
            ax.imshow(images[idx].reshape(h, w), cmap="gray")
            if titles is not None:
                ax.set_title(str(titles[idx]), fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=180, bbox_inches="tight")
    plt.close(fig)

def stratified_split(X, y, train_size=0.6, val_size=0.2, test_size=0.2, random_state=48):
    """Stratified train/val/test split using scikit-learn's train_test_split"""
    # First split: train vs (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=train_size, stratify=y, random_state=random_state
    )
    
    # Second split: val vs test from the remaining data
    # Calculate relative sizes for the second split
    relative_val = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=relative_val, stratify=y_temp, random_state=random_state
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def plot_label_distribution(y_sets, set_names, savepath):
    # y_sets: list of label arrays; ensure same classes across sets
    classes = np.unique(np.concatenate(y_sets))
    counts_per_set = [Counter(y) for y in y_sets]
    width = 0.8 / len(y_sets)
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(12, 4))
    for i, cnt in enumerate(counts_per_set):
        heights = [cnt.get(cls, 0) for cls in classes]
        ax.bar(x + i*width, heights, width=width, label=set_names[i])
    ax.set_xticks(x + width*(len(y_sets)-1)/2)
    ax.set_xticklabels(classes, fontsize=7)
    ax.set_ylabel("Images per person")
    ax.set_xlabel("Person ID")
    ax.set_title("Class distribution across splits (should be balanced)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(savepath, dpi=180, bbox_inches="tight")
    plt.close(fig)

def sample_indices_per_label(labels, k=6, random_state=48):
    rng = np.random.RandomState(random_state)
    by_label = {}
    for idx, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(idx)
    chosen = []
    for lab, idxs in by_label.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        chosen.extend(idxs[:k])
    return chosen

def write_report(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# Load Olivetti + preview
outdir = ensure_dir("outputs")

olivetti = fetch_olivetti_faces(shuffle=True, random_state=48)  # 400 images, shape 64x64
images = olivetti.images
h, w = images.shape[1], images.shape[2]

# Extract features/labels
X_HansRandy = images.reshape(len(images), -1)  # (400, 4096)
y_HansRandy = olivetti.target                 # 40 classes (persons 0..39), 10 images each

# Sample visualization
sample = np.r_[0:20]  # first 20 shuffled faces
plot_faces_grid(
    images[sample], h, w,
    titles=[f"ID {t}" for t in y_HansRandy[sample]],
    n_cols=10,
    savepath=os.path.join(outdir, "01_sample_faces.png"),
    suptitle="Olivetti Faces (sample)"
)

# Stratified splits
# Use 60/20/20 split
X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X_HansRandy, y_HansRandy, train_size=0.6, val_size=0.2, test_size=0.2, random_state=48)

# Verify balance plot
plot_label_distribution(
    [y_train, y_val, y_test],
    ["Train", "Validation", "Test"],
    savepath=os.path.join(outdir, "02_split_balance.png")
)

# PCA (retain 99% variance)
# Fit PCA on training, apply to all splits
pca = PCA(n_components=0.99, svd_solver="full", random_state=48)
pca.fit(X_train)
X_train_pca = pca.transform(X_train)
X_val_pca   = pca.transform(X_val)
X_test_pca  = pca.transform(X_test)
n_pcs = pca.n_components_

# Scree-like plot (explained variance ratio cumulative)
cumsum = np.cumsum(pca.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(6,4))
ax.plot(np.arange(1, len(cumsum)+1), cumsum, marker="o")
ax.axhline(0.99, ls="--")
ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title(f"PCA components (retain 99%): n={n_pcs}")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "03_pca_cumulative.png"), dpi=180, bbox_inches="tight")
plt.close(fig)

# KMeans model selection
# Try k in [10..50], pick best silhouette on training set
k_range = range(10, 51)  # inclusive 50
k2score = {}
k2model = {}
for k in k_range:
    # n_init='auto' in new sklearn; to be robust across versions, set explicit n_init
    km = KMeans(n_clusters=k, random_state=48, n_init=10)
    km.fit(X_train_pca)
    labels_k = km.labels_
    # Silhouette requires >1 label; always true for k>=2
    score = silhouette_score(X_train_pca, labels_k, metric="euclidean")
    k2score[k] = score
    k2model[k] = km

best_k = max(k2score, key=k2score.get)
best_km = k2model[best_k]

# Plot silhouette scores over k
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(list(k2score.keys()), list(k2score.values()), marker="o")
ax.set_xlabel("k (number of clusters)")
ax.set_ylabel("Silhouette score")
ax.set_title(f"KMeans model selection (best k={best_k}, score={k2score[best_k]:.3f})")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "04_kmeans_silhouette.png"), dpi=180, bbox_inches="tight")
plt.close(fig)

# Visualize clusters
# For a few clusters, show sample member images
def visualize_kmeans_clusters(km, X_source_pca, X_source_raw, n_clusters_to_show=6, samples_per_cluster=8, prefix="05"):
    rng = np.random.RandomState(7)
    labels = km.predict(X_source_pca)  # cluster assignment
    chosen_clusters = np.linspace(0, km.n_clusters-1, num=n_clusters_to_show, dtype=int)
    all_panels = []
    for cid in chosen_clusters:
        idxs = np.where(labels == cid)[0]
        rng.shuffle(idxs)
        pick = idxs[:samples_per_cluster]
        all_panels.append(X_source_raw[pick])
        title = f"k={km.n_clusters} cluster {cid} ({len(idxs)} imgs)"
        plot_faces_grid(
            X_source_raw[pick], h, w,
            savepath=os.path.join(outdir, f"{prefix}_cluster_{cid}.png"),
            suptitle=title
        )
    return chosen_clusters

chosen_cids = visualize_kmeans_clusters(
    best_km, X_train_pca, X_train, n_clusters_to_show=6, samples_per_cluster=10, prefix="05"
)

# Classifier with K-fold CV (PCA features)
# SVM with RBF; 5-fold CV on training set
clf_pca = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=48)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=48)
cv_scores = cross_val_score(clf_pca, X_train_pca, y_train, cv=cv, scoring="accuracy")
clf_pca.fit(X_train_pca, y_train)
val_pred_pca = clf_pca.predict(X_val_pca)
val_acc_pca = accuracy_score(y_val, val_pred_pca)

# KMeans distance features + classifier
# Use distances to centers as features
X_train_kdist = best_km.transform(X_train_pca)
X_val_kdist   = best_km.transform(X_val_pca)
X_test_kdist  = best_km.transform(X_test_pca)

# Train classifier on distance features; evaluate on val
clf_kdist = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=48)
cv_kdist = cross_val_score(clf_kdist, X_train_kdist, y_train, cv=cv, scoring="accuracy")
clf_kdist.fit(X_train_kdist, y_train)
val_pred_kdist = clf_kdist.predict(X_val_kdist)
val_acc_kdist = accuracy_score(y_val, val_pred_kdist)

# DBSCAN sweep + visualization + rationale
# Preprocess: we already have PCA. Standardize PCA space for isotropic scale.
scaler = StandardScaler()
X_train_pca_std = scaler.fit_transform(X_train_pca)
X_val_pca_std   = scaler.transform(X_val_pca)
X_test_pca_std  = scaler.transform(X_test_pca)

# Try various eps/min_samples
eps_values = np.linspace(1.0, 6.0, num=11)  # 1.0, 1.5, ..., 6.0 in std-PCA space
min_samples_options = [3, 5, 10]

dbscan_results = []  # list of dicts with stats
best_db = None
best_db_score = -np.inf  # simple heuristic based on (#clusters, noise fraction)

def dbscan_fit_stats(X, eps, ms):
    db = DBSCAN(eps=eps, min_samples=ms, metric="euclidean", n_jobs=None)
    labels = db.fit_predict(X)
    n_noise = np.sum(labels == -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    return db, labels, n_clusters, n_noise

for eps in eps_values:
    for ms in min_samples_options:
        db, labels, n_clusters, n_noise = dbscan_fit_stats(X_train_pca_std, eps, ms)
        # Heuristic: prefer multiple clusters (>=2), lower noise proportion
        noise_frac = n_noise / len(labels)
        score = (n_clusters >= 2) * (1.0 - noise_frac) * n_clusters
        dbscan_results.append({
            "eps": eps, "min_samples": ms,
            "n_clusters": n_clusters, "n_noise": int(n_noise),
            "noise_frac": noise_frac, "score": score
        })
        if score > best_db_score:
            best_db_score = score
            best_db = db

# Apply best DBSCAN to full standardized PCA train + val for visualization purposes
best_labels = best_db.fit_predict(X_train_pca_std)
unique_clusters = sorted([c for c in set(best_labels) if c != -1])
# Visualize sample images from some clusters (ignore noise = -1)
for cid in unique_clusters[:6]:
    idxs = np.where(best_labels == cid)[0]
    show = idxs[:12]
    plot_faces_grid(
        X_train[show], h, w,
        savepath=os.path.join(outdir, f"08_dbscan_cluster_{cid}.png"),
        suptitle=f"DBSCAN cluster {cid} (n={len(idxs)})"
    )

# Build analysis report (markdown)
report_lines = []
P = report_lines.append

P(f"# Olivetti Faces Analysis Report")
P("")
P(f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_")
P("")
P("## 1) Dataset & Samples")
P("- Loaded the Olivetti Faces dataset (400 images, 40 persons, 10 images per person, 64×64 grayscale).")
P("- Features/labels stored in variables `X_HansRandy` and `y_HansRandy` as requested.")
P("![Sample faces](outputs/01_sample_faces.png)")
P("")
P("## 2) Stratified Train/Validation/Test Split")
P("- Split ratio: **60% train / 20% validation / 20% test**.")
P("  - **Rationale:** With only 10 images per person, a 60% training split yields 6 images per identity for model fitting; the 20%/20% splits leave 2 images each for validation and test, preserving person-level balance for fair model selection and final evaluation.")
P("- We used stratified sampling to keep the class counts equal across all sets.")
P("![Class distribution balance](outputs/02_split_balance.png)")
P("")
P("## 3) PCA (99% Variance)")
P(f"- PCA fit **on training** only, then applied to validation/test.")
P(f"- Number of components selected to reach 99% variance: **{n_pcs}**.")
P("![PCA cumulative variance](outputs/03_pca_cumulative.png)")
P("")
P("## 4) K-Means Model Selection")
P(f"- Explored k from 10 to 50; selected the best by **silhouette score** on training PCA features.")
P(f"- **Best k = {best_k}**, silhouette = **{k2score[best_k]:.3f}**.")
P("![KMeans silhouette vs k](outputs/04_kmeans_silhouette.png)")
P("")
P("## 5) Cluster Visualizations & Observations")
P("- Below are example panels (a few clusters) showing member faces; clusters often group images with similar pose/lighting of several identities rather than pure identities, which is expected since K-Means minimizes Euclidean distortion in PCA space (sensitive to illumination/pose).")
for cid in chosen_cids:
    P(f"![KMeans cluster {cid}](outputs/05_cluster_{cid}.png)")
P("")
P("**Observation:** Clusters tend to group visually similar **appearance conditions** (pose/lighting) more than exact identities. Some clusters show partial identity consistency, but cluster purity varies.")
P("")
P("## 6) Classifier with K-Fold CV (PCA Features)")
P("- Chosen classifier: **RBF SVM**.")
P(f"- 5-fold CV (train set) accuracy (mean ± std): **{np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}**.")
P(f"- Validation accuracy: **{val_acc_pca:.3f}**.")
P("")
P("## 7) K-Means Distance Features + Classifier")
P(f"- Using the best K-Means (k={best_k}), we transformed PCA features to **distance-to-centroid** features via `.transform()`.")
P(f"- 5-fold CV (train set) accuracy on distance features: **{np.mean(cv_kdist):.3f} ± {np.std(cv_kdist):.3f}**.")
P(f"- Validation accuracy on distance features: **{val_acc_kdist:.3f}**.")
P("")
improv = "improves" if val_acc_kdist > val_acc_pca else "does not improve"
P(f"**Comparison:** On this run, K-Means distance feature classifier **{improv}** over the direct PCA feature classifier "
  f"({val_acc_kdist:.3f} vs {val_acc_pca:.3f} on validation).")
P("")
P("## 8) DBSCAN (Density-Based Clustering)")
# Summarize best DBSCAN
best_row = max(dbscan_results, key=lambda d: d["score"])
P("- We standardized the PCA space (mean 0, unit variance per component) before DBSCAN to make `eps` comparable across dimensions.")
P("- Swept `eps` in [1.0, 6.0] and `min_samples` in {3, 5, 10}.")
P(f"- A representative setting with good structure: **eps={best_row['eps']:.2f}**, **min_samples={best_row['min_samples']}**, "
  f"clusters={best_row['n_clusters']}, noise={best_row['n_noise']} (noise fraction={best_row['noise_frac']:.2f}).")
P("- Example clusters (images) from DBSCAN:")
for cid in unique_clusters[:6]:
    P(f"![DBSCAN cluster {cid}](outputs/08_dbscan_cluster_{cid}.png)")
P("")
P("**Rationale for Distance Measure & eps:**")
P(textwrap.fill(
    "We used Euclidean distance in standardized PCA space. PCA concentrates signal in the first components and "
    "removes pixel-level redundancy, while standardization equalizes component scales so no single axis dominates. "
    "For DBSCAN, eps represents a neighborhood radius: too small yields many points labeled as noise; too large merges "
    "distinct groups. We selected eps by scanning a range and preferring solutions with multiple clusters and reasonable "
    "noise fractions, reflecting meaningful group structure in this dataset.", width=100))
P("")
P("---")
P("### Notes")
P("- All figures are saved under `outputs/`.")
P("- Random seeds are fixed where applicable for reproducibility.")
P("- With only 10 images per identity, identity-pure clustering is hard; pose/lighting often dominate.")
P("")

write_report(os.path.join(outdir, "analysis_report.md"), report_lines)

# Also print a concise console summary
print("\n==== SUMMARY ====")
print(f"PCA n_components (99% var): {n_pcs}")
print(f"Best KMeans k: {best_k} | silhouette: {k2score[best_k]:.3f}")
print(f"SVM (PCA) CV mean acc: {np.mean(cv_scores):.3f}  val acc: {val_acc_pca:.3f}")
print(f"SVM (KMeans distances) CV mean acc: {np.mean(cv_kdist):.3f}  val acc: {val_acc_kdist:.3f}")
print(f"DBSCAN best (heuristic): eps={best_row['eps']:.2f}, min_samples={best_row['min_samples']}, "
      f"clusters={best_row['n_clusters']}, noise_frac={best_row['noise_frac']:.2f}")
print("Artifacts written to ./outputs (figures) and ./outputs/analysis_report.md")
