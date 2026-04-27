import os
import subprocess
import sys

scripts = {
    "Exp1_NaiveBayes_Document": """# %% [markdown]
# # Experiment 1: Naïve Bayes Classifier for Document Classification using CSV Dataset
# %%
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Create a sample CSV dataset
data = {
    'text': ['I love this movie', 'This movie is terrible', 'Great acting and plot', 'I hated the ending', 'Best film of the year', 'Waste of time'],
    'label': ['positive', 'negative', 'positive', 'negative', 'positive', 'negative']
}
df = pd.DataFrame(data)
df.to_csv('movie_reviews.csv', index=False)

# Load the dataset
loaded_df = pd.read_csv('movie_reviews.csv')
print("Dataset Loaded:")
print(loaded_df)

# Vectorize text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(loaded_df['text'])
y = loaded_df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Train Naive Bayes
clf = MultinomialNB()
clf.fit(X_train, y_train)

# Predict and Evaluate
y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
""",

    "Exp2_NaiveBayes_Metrics": """# %% [markdown]
# # Experiment 2: Performance Evaluation of Naïve Bayes Classifier
# %%
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# Load Breast Cancer Dataset
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# Train Gaussian Naive Bayes
clf = GaussianNB()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Calculate Metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("\\nClassification Report:\\n", classification_report(y_test, y_pred))
""",

    "Exp3_BayesianNetwork_Construction": """# %% [markdown]
# # Experiment 3: Construction of Bayesian Network for Heart Disease Diagnosis
# %%
import pandas as pd
import warnings
from ucimlrepo import fetch_ucirepo
from pgmpy.estimators import HillClimbSearch, BIC

warnings.filterwarnings('ignore')

# Fetch heart disease dataset
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets
df = pd.concat([X, y], axis=1).dropna()

# Using a subset of columns for simpler graph construction
subset_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'num']
df_subset = df[subset_cols]

# Discretize continuous columns
for col in ['age', 'trestbps', 'chol']:
    df_subset[col] = pd.qcut(df_subset[col], q=3, labels=False, duplicates='drop')

print("Constructing Bayesian Network Structure...")
# Apply Hill Climbing Search
hc = HillClimbSearch(df_subset)
best_model = hc.estimate(scoring_method=BIC(df_subset))
print("Edges of Constructed Network:")
print(best_model.edges())
""",

    "Exp4_BayesianNetwork_Diagnosis": """# %% [markdown]
# # Experiment 4: Medical Diagnosis using Bayesian Networks
# %%
import pandas as pd
import warnings
from ucimlrepo import fetch_ucirepo
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

warnings.filterwarnings('ignore')

# Fetch Dataset
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets
df = pd.concat([X, y], axis=1).dropna()

# Subset and Discretize
subset_cols = ['sex', 'cp', 'exang', 'num']
df_subset = df[subset_cols].copy()

# Define structural edges manually based on domain knowledge for simplicity
model = DiscreteBayesianNetwork([('sex', 'cp'), ('cp', 'num'), ('exang', 'num')])

# Fit parameters
model.fit(df_subset, estimator=MaximumLikelihoodEstimator)

# Inference
infer = VariableElimination(model)
# Predict diagnosis given symptoms
q = infer.query(variables=['num'], evidence={'cp': 1, 'sex': 1})
print("Diagnosis probabilities given Chest Pain=1 and Sex=1:")
print(q)
""",

    "Exp5_EM_Clustering": """# %% [markdown]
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
""",

    "Exp6_EM_vs_KMeans": """# %% [markdown]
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
""",

    "Exp7_PCA_Iris": """# %% [markdown]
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
""",

    "Exp8_kNN_DecisionBoundaries": """# %% [markdown]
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
""",

    "Exp9_SVM_RBF": """# %% [markdown]
# # Experiment 9: SVM with RBF Kernel for Binary Classification
# %%
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# StandardScaler is crucial for SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SVM with RBF Kernel
svm = SVC(kernel='rbf', gamma='scale', C=1.0)
svm.fit(X_train_scaled, y_train)
y_pred = svm.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\\n", classification_report(y_test, y_pred))
""",

    "Exp10_NeuralNetwork_Ethics": """# %% [markdown]
# # Experiment 10: Classification using Neural Networks with Ethical Considerations
# %%
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# Normalization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Neural Network Configuration
nn = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
nn.fit(X_train_scaled, y_train)

y_pred = nn.predict(X_test_scaled)
print(f"Neural Network Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# Ethical and Human-Centered Considerations
print("\\n--- Ethical and Human-Centered Considerations ---")
print("1. Bias & Fairness: Neural networks learn from data. If historical medical data represents certain demographics disproportionately, predictions may be biased against underrepresented groups.")
print("2. Explainability/Interpretability: Unlike Decision Trees, MLPs act as 'black boxes'. In medical contexts (like cancer diagnosis), it is crucial to supplement NN models with explanation tools (like LIME or SHAP).")
print("3. Accountability: While models offer high accuracy, ultimate diagnostic decisions should remain with medical professionals. Models serve as robust second opinions, not autonomous arbiters.")
"""
}

def run_commands():
    for name, code in scripts.items():
        py_filename = f"{name}.py"
        with open(py_filename, "w", encoding="utf-8") as f:
            f.write(code)
        
        print(f"\\nProcessing {name}...")
        
        # Convert python to notebook
        subprocess.run([sys.executable, "-m", "jupytext", "--to", "notebook", py_filename])
        
        # Execute the notebook
        jupyter_cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"{name}.ipynb"]
        print(f"Executing: {' '.join(jupyter_cmd)}")
        res = subprocess.run(jupyter_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Error executing {name}.ipynb:")
            print(res.stderr)
        else:
            print(f"Successfully executed {name}.ipynb")

if __name__ == "__main__":
    run_commands()
