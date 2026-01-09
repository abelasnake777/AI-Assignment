import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================
# Load the Dataset
# ============================
file_path = '../Question/Crash_Data.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("\n" + "="*50 + "\n")

# ============================
# b) Part 1: Missing Values
# ============================
print("1. MISSING VALUES ANALYSIS\n")

# Check if missing values exist
if df.isnull().sum().sum() == 0:
    print("No missing values in the dataset.")
else:
    print("Missing values EXIST.\n")
    
    # Count and identify affected columns
    missing_counts = df.isnull().sum()
    missing_percent = (missing_counts / len(df)) * 100
    missing_summary = pd.DataFrame({
        'Missing Count': missing_counts,
        'Missing %': missing_percent.round(2)
    })
    missing_summary = missing_summary[missing_summary['Missing Count'] > 0].sort_values(
        by='Missing Count', ascending=False
    )
    
    print("Columns with missing values (sorted by count):")
    print(missing_summary)
    print(f"\nTotal columns affected: {len(missing_summary)}")
    print(f"Total missing values in dataset: {df.isnull().sum().sum():,}")

    # Visual detection
    plt.figure(figsize=(12, 8))
    missing_summary.head(20)['Missing %'].plot(kind='barh', color='salmon')
    plt.title('Top 20 Columns by % Missing Values')
    plt.xlabel('% Missing')
    plt.gca().invert_yaxis()
    plt.show()

# Decision & Proposed Preprocessing for Missing Values
print("\nProposed treatment for missing values:")
print("- Columns with 100% missing (e.g., Driving License, Region, Zone, Exiting/entering, Contributory Action): DROP entirely.")
print("- High missing (>90%) victim columns (Victim-2/3 details): DROP most of them, keep only Victim-1 if useful.")
print("- Moderate missing numerical (e.g., Driver age ~2%, experience ~8%, Veh Year of Service ~21%): IMPUTE with median.")
print("- Moderate missing categorical (e.g., Vehicle Type ~10%): IMPUTE with mode ('most frequent').")
print("- Low missing target (Accident Type ~23 rows): DROP those rows or impute with mode ('Minor').")

print("\n" + "="*50 + "\n")

# ============================
# b) Part 2: Duplicate Rows
# ============================
print("2. DUPLICATE ROWS ANALYSIS\n")

duplicate_count = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_count}")

if duplicate_count > 0:
    print("\nFirst 5 duplicate rows:")
    print(df[df.duplicated()].head())
else:
    print("No duplicate rows found.")

# Visual (simple bar)
plt.figure(figsize=(6, 4))
plt.bar(['Unique', 'Duplicates'], [len(df) - duplicate_count, duplicate_count], color=['skyblue', 'orange'])
plt.title('Duplicate vs Unique Rows')
plt.ylabel('Count')
plt.show()

# Decision & Proposed Preprocessing for Duplicates
print("\nProposed treatment for duplicates:")
if duplicate_count > 0:
    print(f"- REMOVE all {duplicate_count} duplicate rows (keep='first') to avoid biasing the model.")
else:
    print("- No action needed.")

print("\n" + "="*50 + "\n")

# ============================
# b) Part 3: Anomalies / Outliers
# ============================
print("3. ANOMALIES & UNREALISTIC VALUES ANALYSIS\n")

# Numerical columns for anomaly check
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

print("Basic statistics for numerical features (potential anomalies):")
print(df[num_cols].describe())

# Focus on key columns with likely anomalies
anomaly_cols = [
    'Driver age', 'Driver experiance(years)', 'Veh Year of Service',
    'Victim-1 age', 'Victim-2 age', 'Victim-3 age',
    'Number of fatalities', 'Number of sever injuries', 'Number of minor injuries',
    'Estimated Property damage', 'Date'
]

for col in anomaly_cols:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(f"Min: {df[col].min()} | Max: {df[col].max()} | Mean: {df[col].mean():.2f}")
        
        # Boxplot + Histogram for visual detection
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        # Boxplot
        df[col].plot(kind='box', ax=axes[0], vert=False)
        axes[0].set_title(f'Boxplot of {col}')
        
        # Histogram
        df[col].hist(bins=50, ax=axes[1], color='lightgreen')
        axes[1].set_title(f'Histogram of {col}')
        axes[1].set_xlabel(col)
        axes[1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()

# Summary of identified unrealistic values
print("\nKey Identified Unrealistic/Anomalous Values:")
print("- Driver age: max = 450 (impossible), min = 0")
print("- Driver experiance(years): max = 410 (exceeds realistic human lifespan)")
print("- Veh Year of Service: max = 1110 (clear data entry error)")
print("- Victim-1 age: max = 5000 (obvious typo)")
print("- Victim-2 age: max = 232 (highly unlikely)")
print("- Date: max = 2624 (should be 1–31; likely typo like 26 instead of 6)")
print("- Estimated Property damage: very high variance – possible extreme outliers")

# Possible causes
print("\nPossible Causes:")
print("- Data entry errors (typos, extra zeros)")
print("- Unit confusion or misplaced decimal points")
print("- Legacy system export issues")
print("- No validation checks during data collection")

# Proposed Preprocessing for Anomalies
print("\nProposed treatment for anomalies:")
print("- Driver age: Clip to realistic range (e.g., 16–90), impute outliers with median.")
print("- Driver experience: Cap at reasonable max (e.g., ≤ Driver age - 15), or clip to 0–60.")
print("- Veh Year of Service: Clip to 0–50 years, treat >50 as outliers.")
print("- Victim ages: Similar clipping (0–100), replace extreme values with NaN then impute.")
print("- Date column: Extract valid day (e.g., take modulo 100 if >31), or treat as categorical month/day.")
print("- High monetary/property damage: Apply log transformation or winsorize (cap at 99th percentile).")
print("- General: Use RobustScaler for numerical features (less sensitive to outliers) or remove extreme rows after review.")

print("\n" + "="*50)
print("All analyses for part (b) completed!")
