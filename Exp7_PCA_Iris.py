# %% [markdown]
# # Experiment 7: PCA Feature Extraction on Iris Dataset
# %%
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

iris = load_iris()
X = iris.data
y = iris.target

# Apply PCA
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap='Set1')
plt.title('PCA Feature Extraction on Iris Dataset')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(*scatter.legend_elements(), title="Classes")
plt.savefig('Exp7_plot.png')
print("Saved plot to Exp7_plot.png")
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
