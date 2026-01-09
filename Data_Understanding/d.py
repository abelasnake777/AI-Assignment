import pandas as pd
import matplotlib.pyplot as plt

# ============================
# Load the Dataset
# ============================
file_path = '../Question/Crash_Data.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

print("Dataset loaded successfully!")
print("="*60)
print("\n")

# ============================
# d) Analyze class distribution in the target variable
# ============================
print("CLASS DISTRIBUTION ANALYSIS\n")

# Step 1: Show raw counts before cleaning
print("Raw 'Accident Type' values and counts:")
print(df['Accident Type'].value_counts(dropna=False))
print("\n")

# Step 2: Clean the target variable to exactly 3 classes
df['Accident Type Clean'] = df['Accident Type'].astype(str).str.lower().str.strip()

# Map all variations of PDO to "PDO"
pdo_variants = ['pdo', 'p.d.o', 'pod', 'property damage only', 'pdo ']
df['Accident Type Clean'] = df['Accident Type Clean'].replace(pdo_variants, 'PDO')

# Map "fatal" to "Serious" to create exactly 3 classes as instructed by your teacher
df['Accident Type Clean'] = df['Accident Type Clean'].replace('fatal', 'Serious')

# Replace any remaining strange values and NaN with mode (Minor)
df['Accident Type Clean'] = df['Accident Type Clean'].replace('nan', 'Minor')
df['Accident Type Clean'] = df['Accident Type Clean'].fillna('Minor')

# Final mapping to nice labels
df['Accident Type Clean'] = df['Accident Type Clean'].replace({
    'minor': 'Minor',
    'serious': 'Serious',
    'pdo': 'PDO'
})

# Step 3: Count instances in each class
class_counts = df['Accident Type Clean'].value_counts()
total = len(df)
print("Final class distribution (3 classes):")
for cls, count in class_counts.items():
    percentage = (count / total) * 100
    print(f"   • {cls}: {count:,} instances ({percentage:.2f}%)")

print(f"\nTotal instances: {total:,}")

# Step 4: Visualize class distribution
plt.rcParams['figure.figsize'] = (10, 6)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Bar chart
bars = ax1.bar(class_counts.index, class_counts.values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
ax1.set_title('Class Distribution (Bar Chart)', fontsize=16, fontweight='bold')
ax1.set_ylabel('Number of Instances')
ax1.set_ylim(0, max(class_counts.values) * 1.1)

# Add count labels on top of bars
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, height + 500,
             f'{int(height):,}\n({height/total*100:.1f}%)',
             ha='center', va='bottom', fontweight='bold')

# Pie chart
ax2.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
        colors=['#1f77b4', '#ff7f0e', '#2ca02c'], startangle=90)
ax2.set_title('Class Distribution (Pie Chart)', fontsize=16, fontweight='bold')

plt.suptitle('Target Variable: Accident Type (3 Classes)', fontsize=18, fontweight='bold')
plt.tight_layout()
plt.show()

# Step 5: Proposed preprocessing solution
print("\n" + "="*60)
print("PROPOSED PREPROCESSING SOLUTION\n")
print("1. Cleaning (already shown above):")
print("   - Convert to lowercase and strip spaces")
print("   - Map all PDO variations → 'PDO'")
print("   - Map 'Fatal' → 'Serious'")
print("   - Fill NaN and invalid values with 'Minor' (mode)")
print("\n2. Encoding for neural network:")
print("   - Use Label Encoding: Minor=0, PDO=1, Serious=2")
print("     OR")
print("   - Use One-Hot Encoding (3 columns) if you prefer no ordinal assumption")
print("   Recommended: One-Hot Encoding (safer for neural networks)")
print("\n3. Handling class imbalance:")
print("   - The dataset is imbalanced: Minor (63.3%), PDO (26.9%), Serious (9.8%)")
print("   - Solutions (choose one or combine):")
print("     • Use class_weight='balanced' in your neural network loss function (easiest)")
print("     • Oversample minority class (Serious) using SMOTE")
print("     • Undersample majority class (Minor) – not recommended (loses data)")
print("   Recommended for you: class_weight='balanced' – simple and effective")
print("\n4. Final step in code:")
print("   After cleaning, save the clean target like this:")
print("   y = pd.get_dummies(df['Accident Type Clean'])[['Minor', 'PDO', 'Serious']]")

print("\n" + "="*60)
print("Analysis for part (d) completed!")
print("You can now copy-paste the cleaning code into your main preprocessing script.")
