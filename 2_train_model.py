import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import numpy as np

if not os.path.isfile("gesture_dataset.csv"):
    raise SystemExit("Missing required file: gesture_dataset.csv")

df = pd.read_csv("gesture_dataset.csv")
if "label" not in df.columns:
    raise SystemExit("gesture_dataset.csv is missing the 'label' column.")

df = df.replace([np.inf, -np.inf], np.nan).dropna()
X = df.drop("label", axis=1)
Y = df["label"]

if X.shape[1] != 42:
    raise SystemExit(f"Invalid dataset: expected 42 coordinate columns, found {X.shape[1]}.")
if Y.nunique() < 2:
    raise SystemExit("Invalid dataset: at least 2 gesture labels are required.")

counts = Y.value_counts()
invalid_labels = sorted(set(Y.unique()) - {0, 1, 2, 3})
if invalid_labels:
    raise SystemExit(f"Invalid gesture labels found: {invalid_labels}. Labels must be 0, 1, 2, or 3.")
if counts.min() < 2:
    raise SystemExit("Invalid dataset: each gesture label needs at least 2 samples.")

test_size = max(1, int(round(len(df) * 0.2)))
test_size = min(test_size, len(df) - Y.nunique())
if test_size < Y.nunique():
    raise SystemExit("Not enough samples to create a stratified test split.")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=test_size, random_state=42, stratify=Y
)

neighbor_count = min(5, len(Y_train))
model = KNeighborsClassifier(n_neighbors=max(1, neighbor_count))
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
acc = accuracy_score(Y_test, Y_pred)
print(f"Model Accuracy: {acc*100:.2f}%")

joblib.dump(model, "air_canvas_model.pkl")
print("Saved: air_canvas_model.pkl")