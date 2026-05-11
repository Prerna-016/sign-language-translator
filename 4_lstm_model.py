import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

os.makedirs("model", exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv("data/landmarks.csv", header=None)

X = df.iloc[:, 1:].values  # 63 features
y = df.iloc[:, 0].values   # labels

print(f"Total samples: {len(X)}")
print(f"Classes: {sorted(list(set(y)))}")

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save label encoder
with open("model/lstm_labels.pkl", "wb") as f:
    pickle.dump(le, f)

# Reshape X for LSTM — (samples, timesteps, features)
# 63 features → 21 timesteps × 3 features (x, y, z)
X_reshaped = X.reshape(X.shape[0], 21, 3)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y_categorical,
    test_size=0.2,
    random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# Build LSTM model
print("\nBuilding LSTM model...")
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(21, 3)),
    Dropout(0.3),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(len(le.classes_), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train model
print("\nTraining LSTM model...")
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
print("\nEvaluating model...")
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

acc = accuracy_score(y_true, y_pred)
print(f"\n{'='*40}")
print(f"  LSTM Model Accuracy: {acc * 100:.2f}%")
print(f"{'='*40}")
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.title("Confusion Matrix — LSTM Sign Language Classifier")
plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("model/lstm_confusion_matrix.png", dpi=150, bbox_inches='tight')
print("LSTM Confusion matrix saved!")

# Training history plot
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('LSTM Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('LSTM Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("model/lstm_training_history.png", dpi=150, bbox_inches='tight')
print("Training history plot saved!")

# Save model
model.save("model/lstm_model.keras")
print("LSTM model saved — model/lstm_model.keras")

print(f"\n{'='*40}")
print("LSTM Training Complete!")
print(f"Random Forest Accuracy : 99.62%")
print(f"LSTM Accuracy          : {acc * 100:.2f}%")
print(f"{'='*40}")