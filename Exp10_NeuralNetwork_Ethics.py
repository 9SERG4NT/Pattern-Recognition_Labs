# %% [markdown]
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
print("\n--- Ethical and Human-Centered Considerations ---")
print("1. Bias & Fairness: Neural networks learn from data. If historical medical data represents certain demographics disproportionately, predictions may be biased against underrepresented groups.")
print("2. Explainability/Interpretability: Unlike Decision Trees, MLPs act as 'black boxes'. In medical contexts (like cancer diagnosis), it is crucial to supplement NN models with explanation tools (like LIME or SHAP).")
print("3. Accountability: While models offer high accuracy, ultimate diagnostic decisions should remain with medical professionals. Models serve as robust second opinions, not autonomous arbiters.")
