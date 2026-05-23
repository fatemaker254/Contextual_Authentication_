import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle

df = pd.read_csv("features.csv")

users = df.iloc[:,0].unique()
X_cols = df.columns[1:]

models = {}

for user in users:

    genuine = df[df.iloc[:,0] == user]
    imposters = df[df.iloc[:,0] != user]

    if len(genuine) < 10:
        continue

    imposters = imposters.sample(n=len(genuine), random_state=42)

    X = pd.concat([genuine, imposters])[X_cols]
    y = np.array([1]*len(genuine) + [0]*len(imposters))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_scaled, y)

    models[user] = {
        "model": model,
        "scaler": scaler
    }

with open("models.pkl","wb") as f:
    pickle.dump(models,f)

print("Training complete")