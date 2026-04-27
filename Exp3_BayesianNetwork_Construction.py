# %% [markdown]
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
