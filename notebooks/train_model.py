import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

print("Loading data...")
train_df = pd.read_csv('../dataset/mitbih_train.csv', header=None)
test_df  = pd.read_csv('../dataset/mitbih_test.csv',  header=None)
X_train = train_df.iloc[:, :187].values
y_train = train_df.iloc[:, 187].values.astype(int)
X_test  = test_df.iloc[:, :187].values
y_test  = test_df.iloc[:, 187].values.astype(int)
X_train = X_train.reshape(-1, 187, 1)
X_test  = X_test.reshape(-1, 187, 1)

print(f"Class distribution train: {np.bincount(y_train)}")

# Oversample minority classes instead of class weights
from sklearn.utils import resample

dfs = []
for cls in range(5):
    idx = np.where(y_train == cls)[0]
    target = max(5000, len(idx))
    if len(idx) < target:
        idx_up = resample(idx, replace=True, n_samples=target, random_state=42)
    else:
        idx_up = idx[:target]
    dfs.append(idx_up)

all_idx = np.concatenate(dfs)
np.random.shuffle(all_idx)
X_train_bal = X_train[all_idx]
y_train_bal = y_train[all_idx]
print(f"Balanced class distribution: {np.bincount(y_train_bal)}")

model = Sequential([
    Conv1D(64, 5, activation='relu', input_shape=(187, 1)),
    BatchNormalization(), MaxPooling1D(2), Dropout(0.2),
    Conv1D(128, 3, activation='relu'),
    BatchNormalization(), MaxPooling1D(2), Dropout(0.2),
    LSTM(64), Dropout(0.3),
    Dense(64, activation='relu'), Dropout(0.3),
    Dense(5, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

os.makedirs('../models', exist_ok=True)
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
    ModelCheckpoint('../models/cnn_lstm_model.h5', monitor='val_accuracy', save_best_only=True)
]

history = model.fit(X_train_bal, y_train_bal, validation_split=0.1,
                    epochs=30, batch_size=128, callbacks=callbacks, verbose=1)

y_pred = np.argmax(model.predict(X_test), axis=1)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred,
      target_names=['N-Normal','S-Supra','V-Ventri','F-Fusion','Q-Unknown'], zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['N','S','V','F','Q'], yticklabels=['N','S','V','F','Q'])
plt.title('Confusion Matrix - CardioSense AI')
plt.tight_layout()
plt.savefig('../models/confusion_matrix.png')
plt.show()
print("✅ Model saved to models/cnn_lstm_model.h5")