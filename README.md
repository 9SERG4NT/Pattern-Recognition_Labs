# 🧠 Probabilistic & Machine Learning Lab Experiments

> A comprehensive collection of 10 hands-on machine learning and probabilistic reasoning experiments implemented in Jupyter Notebooks, covering Naïve Bayes, Bayesian Networks, Clustering, PCA, k-NN, SVM, and Neural Networks.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Experiments](#experiments)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Technologies Used](#technologies-used)

---

## Overview

This repository contains practical implementations of fundamental machine learning and probabilistic algorithms as part of a structured laboratory curriculum. Each experiment is self-contained in its own Jupyter Notebook (`.ipynb`) with full code, explanations, outputs, and visualizations baked in.

The experiments are organized across 5 Course Outcomes (COs):

| CO | Focus Area |
|----|-----------|
| CO1 | Naïve Bayes Classification |
| CO2 | Bayesian Networks & Decision Theory |
| CO3 | Clustering Algorithms (EM & K-Means) |
| CO4 | Dimensionality Reduction & k-NN |
| CO5 | SVM & Neural Networks |

---

## Experiments

| # | Notebook | Description | CO |
|---|----------|-------------|-----|
| 1 | [`Exp1_NaiveBayes_Document.ipynb`](Exp1_NaiveBayes_Document.ipynb) | Implementation of Naïve Bayes Classifier for Document Classification using CSV Dataset | CO1 |
| 2 | [`Exp2_NaiveBayes_Metrics.ipynb`](Exp2_NaiveBayes_Metrics.ipynb) | Performance Evaluation using Accuracy, Precision, and Recall Metrics | CO1 |
| 3 | [`Exp3_BayesianNetwork_Construction.ipynb`](Exp3_BayesianNetwork_Construction.ipynb) | Construction of Bayesian Network for Heart Disease Diagnosis (Structure Learning) | CO2 |
| 4 | [`Exp4_BayesianNetwork_Diagnosis.ipynb`](Exp4_BayesianNetwork_Diagnosis.ipynb) | Medical Diagnosis using Bayesian Networks on Standard Heart Disease Dataset | CO2 |
| 5 | [`Exp5_EM_Clustering.ipynb`](Exp5_EM_Clustering.ipynb) | Clustering Analysis using Expectation Maximization (EM) Algorithm | CO3 |
| 6 | [`Exp6_EM_vs_KMeans.ipynb`](Exp6_EM_vs_KMeans.ipynb) | Comparative Study of EM vs K-Means Clustering with Silhouette Score Evaluation | CO3 |
| 7 | [`Exp7_PCA_Iris.ipynb`](Exp7_PCA_Iris.ipynb) | Feature Extraction using Principal Component Analysis (PCA) on Iris Dataset | CO4 |
| 8 | [`Exp8_kNN_DecisionBoundaries.ipynb`](Exp8_kNN_DecisionBoundaries.ipynb) | k-Nearest Neighbors Classification with Decision Boundary Visualization | CO4 |
| 9 | [`Exp9_SVM_RBF.ipynb`](Exp9_SVM_RBF.ipynb) | Binary Classification using SVM with RBF Kernel on Breast Cancer Dataset | CO5 |
| 10 | [`Exp10_NeuralNetwork_Ethics.ipynb`](Exp10_NeuralNetwork_Ethics.ipynb) | Neural Network Classification with Ethical & Human-Centered AI Considerations | CO5 |

---

## Prerequisites

- Python **3.10+**
- `pip` package manager
- VS Code (recommended) with the **Jupyter extension** installed

---

## Installation

**1. Clone the repository:**
```bash
git clone <your-repo-url>
cd Pr_labs
```

**2. Install all required dependencies:**
```bash
pip install -r requirements.txt
```

**3. Verify your kernel in VS Code:**

> ⚠️ **Important:** Make sure the Jupyter Notebook kernel in VS Code matches the Python environment where you ran `pip install`. Click the kernel name in the top-right corner of any `.ipynb` file and select the correct Python interpreter.

---

## Usage

**Option A – Open individually in VS Code / JupyterLab:**
```bash
jupyter lab
```
Then navigate to any `.ipynb` file and run the cells.

**Option B – Re-generate and re-execute all notebooks programmatically:**
```bash
python create_and_run_notebooks.py
```
This script will regenerate all `.py` source files, convert them to `.ipynb` format using `jupytext`, and execute each notebook end-to-end via `nbconvert`.

---

## Project Structure

```
Pr_labs/
│
├── Exp1_NaiveBayes_Document.ipynb       # Experiment 1 - NB Document Classification
├── Exp1_NaiveBayes_Document.py
├── Exp2_NaiveBayes_Metrics.ipynb        # Experiment 2 - NB Metrics Evaluation
├── Exp2_NaiveBayes_Metrics.py
├── Exp3_BayesianNetwork_Construction.ipynb  # Experiment 3 - BN Structure Learning
├── Exp3_BayesianNetwork_Construction.py
├── Exp4_BayesianNetwork_Diagnosis.ipynb # Experiment 4 - BN Medical Inference
├── Exp4_BayesianNetwork_Diagnosis.py
├── Exp5_EM_Clustering.ipynb             # Experiment 5 - EM Clustering
├── Exp5_EM_Clustering.py
├── Exp5_plot.png                        # EM Clustering output plot
├── Exp6_EM_vs_KMeans.ipynb              # Experiment 6 - EM vs K-Means
├── Exp6_EM_vs_KMeans.py
├── Exp7_PCA_Iris.ipynb                  # Experiment 7 - PCA on Iris
├── Exp7_PCA_Iris.py
├── Exp7_plot.png                        # PCA output plot
├── Exp8_kNN_DecisionBoundaries.ipynb    # Experiment 8 - k-NN Decision Boundaries
├── Exp8_kNN_DecisionBoundaries.py
├── Exp8_plot.png                        # Decision boundary plot
├── Exp9_SVM_RBF.ipynb                   # Experiment 9 - SVM with RBF Kernel
├── Exp9_SVM_RBF.py
├── Exp10_NeuralNetwork_Ethics.ipynb     # Experiment 10 - Neural Network + Ethics
├── Exp10_NeuralNetwork_Ethics.py
│
├── create_and_run_notebooks.py          # Master script: generates & runs all notebooks
├── movie_reviews.csv                    # Sample CSV dataset for Experiment 1
├── requirements.txt                     # Python dependency list
└── README.md
```

---

## Datasets

| Dataset | Source | Used In |
|---------|--------|---------|
| Movie Reviews (synthetic) | Generated programmatically | Exp 1 |
| Breast Cancer Wisconsin | `sklearn.datasets` | Exp 2, Exp 9, Exp 10 |
| UCI Heart Disease | `ucimlrepo` (id=45) | Exp 3, Exp 4 |
| Wine Dataset | `sklearn.datasets` | Exp 5, Exp 6 |
| Iris Dataset | `sklearn.datasets` | Exp 7, Exp 8 |

---

## Technologies Used

| Library | Purpose |
|---------|---------|
| `scikit-learn` | ML algorithms (NB, SVM, k-NN, MLP, PCA, KMeans) |
| `pgmpy` | Bayesian Network structure learning & inference |
| `ucimlrepo` | Fetching UCI ML repository datasets |
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `matplotlib` / `seaborn` | Data visualization |
| `jupytext` | Python ↔ Notebook conversion |
| `nbconvert` | Programmatic notebook execution |

---

## License

This project is intended for academic and educational purposes.
