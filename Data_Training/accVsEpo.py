import pandas as pd
import matplotlib.pyplot as plt

# Load training log
log = pd.read_csv("training_log.csv")

print("Available columns:", list(log.columns))

# Plot Accuracy vs Epochs
plt.figure()
plt.plot(log["epoch"], log["train_acc"], label="Training Accuracy")
plt.plot(log["epoch"], log["val_acc"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy vs Epochs")
plt.legend()
plt.grid(True)

plt.show()

