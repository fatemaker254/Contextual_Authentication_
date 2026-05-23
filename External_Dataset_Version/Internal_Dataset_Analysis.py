import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==============================
# 1. LOAD DATA
# ==============================
df = pd.read_csv("keystroke_extracted.csv")

print("\nDataset Loaded Successfully")
print("Shape:", df.shape)

# ==============================
# 2. PREPROCESSING
# ==============================
# Drop non-feature columns
X = df.drop(columns=["subject", "sessionIndex", "rep"])
y = df["subject"]

# Encode user labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print("\nUnique Users:", len(le.classes_))

# ==============================
# 3. TRAIN-TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# ==============================
# 4. SCALING (optional but clean)
# ==============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 5. MODEL TRAINING
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ==============================
# 6. PREDICTIONS
# ==============================
y_pred = model.predict(X_test_scaled)

# ==============================
# 7. EVALUATION
# ==============================
accuracy = accuracy_score(y_test, y_pred)

print("\n========== RESULTS ==========")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==============================
# 8. CROSS-VALIDATION (Fancy)
# ==============================
cv_scores = cross_val_score(model, scaler.transform(X), y_encoded, cv=5)

print("\nCross-Validation Accuracy (5-Fold):")
print("Scores:", cv_scores)
print("Mean CV Accuracy:", np.mean(cv_scores))

# ==============================
# 9. FEATURE IMPORTANCE (Very Fancy)
# ==============================
importances = model.feature_importances_
feature_names = X.columns

feat_imp = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(feat_imp.head(10))

# ==============================
# 10. SAVE MODEL (Optional)
# ==============================
import pickle

with open(" rf_model_custom.pkl", "wb") as f:
    pickle.dump((model, scaler, le), f)

print("\nModel saved as rf_model_custom.pkl")