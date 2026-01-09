import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_excel('../Question/Crash_Data.xlsx', sheet_name='Sheet1')

# ==================== Basic Overview ====================
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values (Top 20 columns with most missing):")
print(df.isnull().sum().sort_values(ascending=False).head(20))

# ==================== Target Variable: Accident Type ====================
print("\nTarget Variable Distribution (Accident Type):")
print(df['Accident Type'].value_counts(dropna=False))

# Plot target distribution
df['Accident Type'].value_counts().plot(kind='bar', title='Accident Type Distribution')
plt.xlabel('Accident Type')
plt.ylabel('Count')
plt.show()

# ==================== Numerical Features ====================
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
print("\nNumerical Columns Summary:")
print(df[num_cols].describe())

# Plot histograms for key numerical features
key_nums = ['Driver age', 'Driver experiance(years)', 'Number of fatalities', 
            'Number of sever injuries', 'Number of minor injuries', 
            'Estimated Property damage', 'Number of involved vehicles']

for col in key_nums:
    if col in df.columns:
        df[col].hist(bins=30, figsize=(8,4))
        plt.title(f'Distribution of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.show()

# ==================== Categorical Features ====================
cat_cols = df.select_dtypes(include=['object']).columns
print("\nUnique values in key categorical columns:")
for col in ['Driver Sex', 'Vehicle Type', 'Road Type', 'Weather Condition', 
            'Light Condition', "Driver's Action", 'Primary Collision type']:
    if col in df.columns:
        print(f"{col}: {df[col].nunique()} unique values")
        print(df[col].value_counts(dropna=False).head(10))
        print("---")

# Plot some important categoricals
important_cats = ['Driver Sex', 'Vehicle Type', 'Primary Collision type', "Driver's Action"]

for col in important_cats:
    if col in df.columns:
        top10 = df[col].value_counts().head(10)
        top10.plot(kind='barh', title=f'Top 10 {col}', figsize=(8,5))
        plt.xlabel('Count')
        plt.show()

# ==================== Missing Values Visualization ====================
missing_percent = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
missing_percent[missing_percent > 0].head(20).plot(kind='bar', title='Top 20 Columns by % Missing Values', figsize=(10,6))
plt.ylabel('% Missing')
plt.show()

print("\nEDA Complete! You can now explore patterns visually above.")
