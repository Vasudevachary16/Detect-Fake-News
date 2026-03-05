# Detecting Fake News

This project builds a fake-news classifier from a news dataset using Python and scikit-learn.

## Files

- `News.csv`: input dataset
- `detect.ipynb`: notebook for preprocessing, training, and evaluation

## Requirements

- Python 3.10+
- Jupyter Notebook / JupyterLab
- Packages:
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `nltk`
  - `tqdm`
  - `matplotlib`

Install packages:

```bash
pip install pandas numpy scikit-learn nltk tqdm matplotlib jupyter
```

## Run

1. Open the notebook:

```bash
jupyter notebook detect.ipynb
```

2. Run cells in order.
3. Ensure your dataset columns are:
   - `text` (news content)
   - `class` (target label, e.g., 0/1)

## Recommended ML Pipeline

1. Clean data (`dropna` on `text` and `class`)
2. Train/test split with stratification
3. Convert text to numeric features using `TfidfVectorizer`
4. Train model (`LogisticRegression`, `DecisionTreeClassifier`, etc.)
5. Evaluate with accuracy + confusion matrix

## Common Errors and Fixes

- `TypeError: expected string or bytes-like object`
  - Cause: non-string values in `text`
  - Fix: convert to string and handle nulls before regex preprocessing

- `ValueError: Input y contains NaN`
  - Cause: missing labels in `class`
  - Fix: `data = data.dropna(subset=["text", "class"]).copy()`

- `ValueError: could not convert string to float`
  - Cause: training model on raw text
  - Fix: vectorize text first (`TfidfVectorizer`)

- `NotFittedError`
  - Cause: calling `predict` before successful `fit`
  - Fix: train model first and predict on the same feature representation

## Minimal Example (Decision Tree)

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("News.csv")
data = data.dropna(subset=["text", "class"]).copy()
data["text"] = data["text"].astype(str)
data["class"] = pd.to_numeric(data["class"], errors="coerce")
data = data.dropna(subset=["class"]).copy()
data["class"] = data["class"].astype(int)

X = data["text"]
y = data["class"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000)
x_train_vec = tfidf.fit_transform(x_train)
x_test_vec = tfidf.transform(x_test)

model = DecisionTreeClassifier(random_state=42)
model.fit(x_train_vec, y_train)

print("Train accuracy:", accuracy_score(y_train, model.predict(x_train_vec)))
print("Test accuracy :", accuracy_score(y_test, model.predict(x_test_vec)))
```

