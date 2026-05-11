import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("data/landmarks.csv", header=None)

# Separate features and labels
X = df.iloc[:, 1:].values   # 63 features (21 landmarks x 3 coordinates)
y = df.iloc[:, 0].values    # labels (A, B, C...)

print(f"Total samples: {len(X)}")
print(f"Classes detected: {sorted(list(set(y)))}")

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# Initialize and train Random Forest Classifier
print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model performance
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n{'='*40}")
print(f"  Model Accuracy: {acc * 100:.2f}%")
print(f"{'='*40}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# Generate and save confusion matrix for research paper
cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y)))
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=sorted(set(y)),
    yticklabels=sorted(set(y))
)
plt.title("Confusion Matrix — ASL Sign Language Classifier")
plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png", dpi=150, bbox_inches='tight')
print("\nConfusion matrix saved — model/confusion_matrix.png")

# Save trained model to disk
with open("model/sign_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save class labels
with open("model/labels.pkl", "wb") as f:
    pickle.dump(sorted(set(y)), f)

print("Trained model saved — model/sign_model.pkl")
print("Class labels saved  — model/labels.pkl")

print(f"\n{'='*40}")
print("Training complete!")
print("Next step: streamlit run 3_app.py")
print(f"{'='*40}")