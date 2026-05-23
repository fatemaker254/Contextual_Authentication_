import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# ==============================
# LOAD MODELS
# ==============================
with open("models.pkl", "rb") as f:
    models = pickle.load(f)

# ==============================
# LOAD FEATURE DATA
# ==============================
df = pd.read_csv("features.csv")

users = df.iloc[:, 0].unique()
X_cols = df.columns[1:]

results = []

print("\nEvaluating model on dataset...\n")

# ==============================
# LOOP OVER USERS
# ==============================
for user in users:

    if user not in models:
        continue

    user_data = df[df.iloc[:, 0] == user]
    other_data = df[df.iloc[:, 0] != user]

    if len(user_data) == 0 or len(other_data) == 0:
        continue

    # Create test set
    X_test = pd.concat([user_data, other_data])[X_cols]
    y_true = np.array([1]*len(user_data) + [0]*len(other_data))

    # Load model
    m = models[user]
    X_scaled = m["scaler"].transform(X_test)

    # Predict
    y_pred = m["model"].predict(X_scaled)

    acc = accuracy_score(y_true, y_pred)

    results.append((user, acc))

    print(f"User: {user} → Accuracy: {acc:.4f}")

# ==============================
# OVERALL ACCURACY
# ==============================
if results:
    overall = np.mean([r[1] for r in results])
    print("\n==============================")
    print(f"Overall Accuracy: {overall:.4f}")
    print("==============================")

else:
    print("No valid results found.")