# %% [markdown]
# # Experiment 8: k-NN Classification and Decision Boundaries
# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from matplotlib.colors import ListedColormap
import warnings
warnings.filterwarnings('ignore')

# We use only two features for easy visualization
iris = load_iris()
X = iris.data[:, :2] # full data
y = iris.target

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X, y)

# Mesh grid
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

plt.figure(figsize=(8, 6))
plt.pcolormesh(xx, yy, Z, cmap=cmap_light)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=20)
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.title("3-Class classification (k = 5, weights = 'uniform')")
plt.xlabel('Sepal length')
plt.ylabel('Sepal width')
plt.savefig('Exp8_plot.png')
print("Saved plot to Exp8_plot.png")
