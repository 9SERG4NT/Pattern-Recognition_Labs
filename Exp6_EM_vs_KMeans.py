# %% [markdown]
# # Experiment 6: Comparative Study of EM and K-Means
# %%
from sklearn.datasets import load_wine
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

wine = load_wine()
X = StandardScaler().fit_transform(wine.data)

# K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
kmeans_labels = kmeans.fit_predict(X)
kmeans_score = silhouette_score(X, kmeans_labels)

# EM
gmm = GaussianMixture(n_components=3, random_state=42)
gmm_labels = gmm.fit_predict(X)
gmm_score = silhouette_score(X, gmm_labels)

print("Cluster Quality Evaluation (Silhouette Score):")
print(f"K-Means Score: {kmeans_score:.4f}")
print(f"EM (GMM) Score:  {gmm_score:.4f}")
