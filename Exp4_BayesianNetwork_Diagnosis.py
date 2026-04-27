# %% [markdown]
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
