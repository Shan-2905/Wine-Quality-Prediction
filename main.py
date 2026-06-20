import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

# ============================================================
# Create images folder if it doesn't exist
# ============================================================

os.makedirs("images", exist_ok=True)

# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("dataset/WineQT.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("LAST 5 ROWS")
print("=" * 60)
print(df.tail())

print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns)

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)
print(df.duplicated().sum())

# Remove duplicates

df = df.drop_duplicates()

print("\n" + "=" * 60)
print("DUPLICATES AFTER CLEANING")
print("=" * 60)
print(df.duplicated().sum())

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df.describe())

# ============================================================
# Quality Distribution
# ============================================================

plt.figure(figsize=(8,5))
sns.countplot(x="quality", data=df)
plt.title("Wine Quality Distribution")
plt.savefig("images/quality_distribution.png")
plt.close()

# ============================================================
# Correlation Heatmap
# ============================================================

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.close()

# ============================================================
# Alcohol vs Quality
# ============================================================

plt.figure(figsize=(8,5))
sns.boxplot(x="quality", y="alcohol", data=df)
plt.title("Alcohol vs Wine Quality")
plt.savefig("images/alcohol_vs_quality.png")
plt.close()

# ============================================================
# Citric Acid vs Quality
# ============================================================

plt.figure(figsize=(8,5))
sns.boxplot(x="quality", y="citric acid", data=df)
plt.title("Citric Acid vs Wine Quality")
plt.savefig("images/citricacid_vs_quality.png")
plt.close()

# ============================================================
# Prepare Data
# ============================================================

X = df.drop(["quality", "Id"], axis=1)
y = df["quality"]

# Convert to Binary Classification
# Quality >= 7 --> Good (1)
# Otherwise --> Bad (0)

y = (y >= 7).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================================
# Random Forest
# ============================================================

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

# ============================================================
# Support Vector Classifier
# ============================================================

svc = SVC()

svc.fit(X_train, y_train)

svc_pred = svc.predict(X_test)

svc_acc = accuracy_score(y_test, svc_pred)

# ============================================================
# SGD Classifier
# ============================================================

sgd = SGDClassifier(random_state=42)

sgd.fit(X_train, y_train)

sgd_pred = sgd.predict(X_test)

sgd_acc = accuracy_score(y_test, sgd_pred)

# ============================================================
# Feature Importance
# ============================================================

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10,6))
importance.plot(kind="bar")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.close()

# ============================================================
# Accuracy Comparison
# ============================================================

models = ["Random Forest", "SVC", "SGD"]

scores = [
    rf_acc,
    svc_acc,
    sgd_acc
]

plt.figure(figsize=(8,5))
plt.bar(models, scores)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.savefig("images/model_accuracy_comparison.png")
plt.close()

# ============================================================
# Print Results
# ============================================================

print("\n" + "=" * 60)
print("MODEL ACCURACY")
print("=" * 60)

print(f"Random Forest Accuracy : {rf_acc:.4f}")
print(f"SVC Accuracy           : {svc_acc:.4f}")
print(f"SGD Accuracy           : {sgd_acc:.4f}")

best_model = models[np.argmax(scores)]

print("\nBest Model :", best_model)

print("\n✅ Analysis Completed Successfully!")
print("✅ Images saved in images folder.")