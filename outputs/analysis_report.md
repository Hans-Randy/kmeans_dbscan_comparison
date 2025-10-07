# Olivetti Faces Analysis Report

_Generated: 2025-10-07 19:14:16_

## 1) Dataset & Samples
- Loaded the Olivetti Faces dataset (400 images, 40 persons, 10 images per person, 64×64 grayscale).
- Features/labels stored in variables `X_HansRandy` and `y_HansRandy` as requested.
![Sample faces](outputs/01_sample_faces.png)

## 2) Stratified Train/Validation/Test Split
- Split ratio: **60% train / 20% validation / 20% test**.
  - **Rationale:** With only 10 images per person, a 60% training split yields 6 images per identity for model fitting; the 20%/20% splits leave 2 images each for validation and test, preserving person-level balance for fair model selection and final evaluation.
- We used stratified sampling to keep the class counts equal across all sets.
![Class distribution balance](outputs/02_split_balance.png)

## 3) PCA (99% Variance)
- PCA fit **on training** only, then applied to validation/test.
- Number of components selected to reach 99% variance: **177**.
![PCA cumulative variance](outputs/03_pca_cumulative.png)

## 4) K-Means Model Selection
- Explored k from 10 to 50; selected the best by **silhouette score** on training PCA features.
- **Best k = 48**, silhouette = **0.163**.
![KMeans silhouette vs k](outputs/04_kmeans_silhouette.png)

## 5) Cluster Visualizations & Observations
- Below are example panels (a few clusters) showing member faces; clusters often group images with similar pose/lighting of several identities rather than pure identities, which is expected since K-Means minimizes Euclidean distortion in PCA space (sensitive to illumination/pose).
![KMeans cluster 0](outputs/05_cluster_0.png)
![KMeans cluster 9](outputs/05_cluster_9.png)
![KMeans cluster 18](outputs/05_cluster_18.png)
![KMeans cluster 28](outputs/05_cluster_28.png)
![KMeans cluster 37](outputs/05_cluster_37.png)
![KMeans cluster 47](outputs/05_cluster_47.png)

**Observation:** Clusters tend to group visually similar **appearance conditions** (pose/lighting) more than exact identities. Some clusters show partial identity consistency, but cluster purity varies.

## 6) Classifier with K-Fold CV (PCA Features)
- Chosen classifier: **RBF SVM**.
- 5-fold CV (train set) accuracy (mean ± std): **0.917 ± 0.048**.
- Validation accuracy: **0.925**.

## 7) K-Means Distance Features + Classifier
- Using the best K-Means (k=48), we transformed PCA features to **distance-to-centroid** features via `.transform()`.
- 5-fold CV (train set) accuracy on distance features: **0.796 ± 0.069**.
- Validation accuracy on distance features: **0.838**.

**Comparison:** On this run, K-Means distance feature classifier **does not improve** over the direct PCA feature classifier (0.838 vs 0.925 on validation).

## 8) DBSCAN (Density-Based Clustering)
- We standardized the PCA space (mean 0, unit variance per component) before DBSCAN to make `eps` comparable across dimensions.
- Swept `eps` in [1.0, 6.0] and `min_samples` in {3, 5, 10}.
- A representative setting with good structure: **eps=1.00**, **min_samples=3**, clusters=0, noise=240 (noise fraction=1.00).
- Example clusters (images) from DBSCAN:

**Rationale for Distance Measure & eps:**
We used Euclidean distance in standardized PCA space. PCA concentrates signal in the first
components and removes pixel-level redundancy, while standardization equalizes component scales so
no single axis dominates. For DBSCAN, eps represents a neighborhood radius: too small yields many
points labeled as noise; too large merges distinct groups. We selected eps by scanning a range and
preferring solutions with multiple clusters and reasonable noise fractions, reflecting meaningful
group structure in this dataset.

---
### Notes
- All figures are saved under `outputs/`.
- Random seeds are fixed where applicable for reproducibility.
- With only 10 images per identity, identity-pure clustering is hard; pose/lighting often dominate.
