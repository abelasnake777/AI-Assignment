import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load CSV files
# -----------------------------
metrics_file = "evaluation_metrics_no_dependencies.csv"
cm_file = "confusion_matrix_no_dependencies.csv"

metrics_df = pd.read_csv(metrics_file)
cm_df = pd.read_csv(cm_file, index_col=0)

# -----------------------------
# Plot Evaluation Metrics
# -----------------------------
labels = metrics_df['Class'][:-1]  # Exclude Macro row
precision = metrics_df['Precision'][:-1]
recall = metrics_df['Recall'][:-1]
f1 = metrics_df['F1-Score'][:-1]

x = range(len(labels))

plt.figure(figsize=(8,5))
plt.bar(x, precision, width=0.2, label='Precision', align='center')
plt.bar([i + 0.2 for i in x], recall, width=0.2, label='Recall', align='center')
plt.bar([i + 0.4 for i in x], f1, width=0.2, label='F1-Score', align='center')

plt.xticks([i + 0.2 for i in x], labels)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Evaluation Metrics per Class")
plt.legend()
plt.show()

# -----------------------------
# Plot Confusion Matrix
# -----------------------------
fig, ax = plt.subplots(figsize=(6,5))
cax = ax.matshow(cm_df.values, cmap='Blues')

# Add color bar
plt.colorbar(cax)

# Set ticks and labels
ax.set_xticks(range(len(cm_df.columns)))
ax.set_yticks(range(len(cm_df.index)))
ax.set_xticklabels(cm_df.columns)
ax.set_yticklabels(cm_df.index)

# Add numbers on cells using pure Python
for i in range(cm_df.shape[0]):
    for j in range(cm_df.shape[1]):
        ax.text(j, i, str(cm_df.iloc[i, j]), ha='center', va='center', color='black')

plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("Confusion Matrix")
plt.show()

