import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ------------------ LOAD DATA ------------------
df = pd.read_csv("dataset.csv")

data = df.values

X = data[:, :-1]
y = data[:, -1]

# ------------------ AUTO DETECT CLASSES ------------------
num_classes = len(np.unique(y))
print("🎯 Total Classes:", num_classes)

# ------------------ RESHAPE ------------------
X = X.reshape(-1, 30, 128)

# ------------------ ONE HOT ENCODING ------------------
y = to_categorical(y, num_classes=num_classes)

# ------------------ TRAIN TEST SPLIT ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------ MODEL ------------------
model = Sequential()

model.add(LSTM(128, return_sequences=True, input_shape=(30, 128)))
model.add(Dropout(0.3))

model.add(LSTM(64))
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))

# 🔥 IMPORTANT: dynamic output layer
model.add(Dense(num_classes, activation='softmax'))

# ------------------ COMPILE ------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ------------------ TRAIN ------------------
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ------------------ EVALUATE ------------------
loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {acc:.4f}")

# ------------------ SAVE MODEL ------------------
model.save("isl_model.h5")

print("🎯 Model trained and saved as isl_model.h5")