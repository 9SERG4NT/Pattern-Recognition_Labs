# %% [markdown]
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
