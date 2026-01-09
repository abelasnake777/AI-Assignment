# task4_train_crash_model_safe.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

# -------------------------
# 1. Load preprocessed CSV
# -------------------------
print("Loading preprocessed_crash_data.csv...")
data = np.genfromtxt('../Task_2/preprocessed_crash_data.csv', delimiter=',', skip_header=1)

# Features & targets
X = data[:, :-3]  # all except last 3
y = data[:, -3:]  # last 3 columns are one-hot targets

print(f"Total samples: {len(data)}")
print(f"Feature dimension: {X.shape[1]}")

# -------------------------
# 2. Train / Val / Test Split
# -------------------------
np.random.seed(42)
indices = np.arange(len(X))
np.random.shuffle(indices)

y_labels = np.argmax(y, axis=1)

train_end = int(0.7 * len(X))
val_end = int(0.85 * len(X))

train_idx = indices[:train_end]
val_idx = indices[train_end:val_end]
test_idx = indices[val_end:]

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# -------------------------
# 3. Model Definition
# -------------------------
model = Sequential([
    Dense(256, activation='relu', input_shape=(X.shape[1],), kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.2),

    Dense(3, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Model ready!")
model.summary()

# -------------------------
# 4. Compute Class Weights Safely
# -------------------------
unique, counts = np.unique(y_labels, return_counts=True)
class_weights = len(y_labels) / (len(unique) * counts)
class_weight_dict = {int(unique[i]): float(class_weights[i]) for i in range(len(unique))}
print(f"Class weights: {class_weight_dict}")

# -------------------------
# 5. Callbacks
# -------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

# -------------------------
# 6. Training
# -------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=64,
    epochs=100,
    callbacks=[early_stop],
    class_weight=class_weight_dict,
    verbose=1
)

# -------------------------
# 7. Save Training Logs to CSV
# -------------------------
log_file = "training_log.csv"
with open(log_file, "w") as f:
    f.write("epoch,train_loss,val_loss,train_acc,val_acc\n")
    for i in range(len(history.history['loss'])):
        f.write(f"{i+1},{history.history['loss'][i]},{history.history['val_loss'][i]},"
                f"{history.history['accuracy'][i]},{history.history['val_accuracy'][i]}\n")

print(f"Training logs saved to {log_file}")

# -------------------------
# 8. Save Model
# -------------------------
model.save("crash_model_task4.h5")
print("Model saved as crash_model_task4.h5")
print("Task 4 complete!")
