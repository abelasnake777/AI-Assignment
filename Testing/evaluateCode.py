# task5_evaluate_crash_model_no_dependencies.py
import numpy as np
from tensorflow.keras.models import load_model
import csv

# -------------------------
# 1. Load preprocessed CSV
# -------------------------
print("Loading preprocessed_crash_data.csv...")
data = np.genfromtxt('../Task_2/preprocessed_crash_data.csv', delimiter=',', skip_header=1)

X = data[:, :-3]
y = data[:, -3:]
y_labels = np.argmax(y, axis=1)  # numeric labels 0,1,2

# -------------------------
# 2. Recreate train/val/test split
# -------------------------
np.random.seed(42)
indices = np.arange(len(X))
np.random.shuffle(indices)

train_end = int(0.7 * len(X))
val_end = int(0.85 * len(X))

test_idx = indices[val_end:]

X_test = X[test_idx]
y_test = y[test_idx]
y_test_labels = np.argmax(y_test, axis=1)

print(f"Test samples: {len(X_test)}")

# -------------------------
# 3. Load trained model
# -------------------------
model = load_model("../Task_4/crash_model_task4.h5")
print("Model loaded successfully!")

# -------------------------
# 4. Predict on test set
# -------------------------
y_pred_probs = model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1)

# -------------------------
# 5. Compute metrics manually
# -------------------------
classes = ['Minor', 'PDO', 'Serious']
n_classes = len(classes)

# Confusion matrix
cm = np.zeros((n_classes, n_classes), dtype=int)
for t, p in zip(y_test_labels, y_pred_labels):
    cm[t, p] += 1

# Accuracy
accuracy = np.trace(cm) / np.sum(cm)

# Precision, Recall, F1-score per class
precision = np.zeros(n_classes)
recall = np.zeros(n_classes)
f1_score = np.zeros(n_classes)
support = np.zeros(n_classes, dtype=int)

for i in range(n_classes):
    tp = cm[i, i]
    fp = np.sum(cm[:, i]) - tp
    fn = np.sum(cm[i, :]) - tp
    support[i] = np.sum(cm[i, :])

    precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score[i] = (2 * precision[i] * recall[i]) / (precision[i] + recall[i]) if (precision[i] + recall[i]) > 0 else 0.0

# Macro averages
precision_macro = np.mean(precision)
recall_macro = np.mean(recall)
f1_macro = np.mean(f1_score)

# -------------------------
# 6. Print metrics
# -------------------------
print("\nEvaluation Metrics:")
print(f"Overall Accuracy: {accuracy:.4f}\n")
print(f"{'Class':<10} {'Precision':>9} {'Recall':>7} {'F1-Score':>9} {'Support':>7}")
for i, cls in enumerate(classes):
    print(f"{cls:<10} {precision[i]:9.4f} {recall[i]:7.4f} {f1_score[i]:9.4f} {support[i]:7d}")

print(f"\nMacro-Averaged: Precision={precision_macro:.4f}, Recall={recall_macro:.4f}, F1-Score={f1_macro:.4f}")

# -------------------------
# 7. Save metrics to CSV (manual, no pandas)
# -------------------------
metrics_file = "evaluation_metrics_no_dependencies.csv"
with open(metrics_file, "w", newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Class', 'Precision', 'Recall', 'F1-Score', 'Support'])
    for i, cls in enumerate(classes):
        writer.writerow([cls, f"{precision[i]:.4f}", f"{recall[i]:.4f}", f"{f1_score[i]:.4f}", support[i]])
    # Macro row
    writer.writerow(['Macro', f"{precision_macro:.4f}", f"{recall_macro:.4f}", f"{f1_macro:.4f}", np.sum(support)])

print(f"Evaluation metrics saved to {metrics_file}")

# -------------------------
# 8. Save confusion matrix to CSV (manual)
# -------------------------
cm_file = "confusion_matrix_no_dependencies.csv"
with open(cm_file, "w", newline='') as f:
    writer = csv.writer(f)
    writer.writerow([''] + classes)  # header
    for i, cls in enumerate(classes):
        writer.writerow([cls] + cm[i].tolist())

print(f"Confusion matrix saved to {cm_file}")

