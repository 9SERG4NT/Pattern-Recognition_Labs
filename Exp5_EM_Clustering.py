# %% [markdown]
# # Experiment 5: EM Algorithm Clustering Analysis
# %%
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Load dataset
wine = load_wine()
X = wine.data

# Apply EM (Gaussian Mixture)
gmm = GaussianMixture(n_components=3, random_state=42)
labels = gmm.fit_predict(X)

# Reduce dimensions for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Plot
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis')
plt.title('EM Clustering (GaussianMixture) on Wine Dataset (PCA-reduced)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.savefig('Exp5_plot.png')
print("Clustering Plot saved to Exp5_plot.png")
