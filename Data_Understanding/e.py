import pandas as pd

# ============================
# Load the Dataset
# ============================
file_path = '../Question/Crash_Data.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("\n" + "="*80 + "\n")

# ============================
# e) Summary Statistics of Each Feature (Console Output Only)
# ============================
print("SUMMARY STATISTICS FOR EACH FEATURE\n")
print("This section provides descriptive statistics for all features in the dataset.")
print("Numerical features: count, mean, std, min, 25%, 50%, 75%, max + missing info")
print("Categorical features: count, unique values, top value, frequency, missing %")
print("\n" + "-"*80 + "\n")

# Separate numerical and categorical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

# Remove pure ID column from numerical summary
if 'Accident ID' in num_cols:
    num_cols.remove('Accident ID')

print(f"Found {len(num_cols)} numerical features:")
print(", ".join(num_cols))
print(f"\nFound {len(cat_cols)} categorical features:")
print(", ".join(cat_cols))
print("\n" + "="*80 + "\n")

# ============================
# 1. Numerical Features Summary
# ============================
print("1. NUMERICAL FEATURES - DESCRIPTIVE STATISTICS\n")

if num_cols:
    # Standard describe
    num_summary = df[num_cols].describe().round(2)
    
    # Add missing count and percentage
    missing_num = df[num_cols].isnull().sum()
    missing_pct_num = (missing_num / len(df) * 100).round(2)
    
    # Create enhanced summary dataframe
    enhanced_num = num_summary.copy()
    enhanced_num.loc['missing_count'] = missing_num.values
    enhanced_num.loc['missing_%'] = missing_pct_num.values
    
    # Transpose for better readability in console
    print(enhanced_num.T.to_string())
    print("\n")
else:
    print("No numerical features found.\n")

# ============================
# 2. Categorical Features Summary
# ============================
print("2. CATEGORICAL FEATURES - DESCRIPTIVE STATISTICS\n")

if cat_cols:
    cat_summary_list = []
    
    for col in cat_cols:
        count = df[col].count()                    # non-missing count
        unique = df[col].nunique()                 # number of unique values
        top = df[col].mode()[0] if not df[col].mode().empty else 'None'
        freq = df[col].value_counts().iloc[0] if not df[col].empty else 0
        missing_count = df[col].isnull().sum()
        missing_pct = round(missing_count / len(df) * 100, 2)
        
        cat_summary_list.append({
            'Feature': col,
            'Count': count,
            'Unique': unique,
            'Top Value': top,
            'Top Freq': freq,
            'Missing Count': missing_count,
            'Missing %': missing_pct
        })
    
    cat_summary_df = pd.DataFrame(cat_summary_list)
    # Sort by missing percentage descending
    cat_summary_df = cat_summary_df.sort_values(by='Missing %', ascending=False)
    
    print(cat_summary_df.to_string(index=False))
    print("\n")
else:
    print("No categorical features found.\n")

# ============================
# 3. Proposed Preprocessing Based on Summary Statistics
# ============================
print("3. PROPOSED PREPROCESSING SOLUTIONS BASED ON SUMMARY STATISTICS\n")

print("• Numerical Features:")
print("   - Wide ranges and outliers visible in several columns (e.g., Estimated Property damage, ages, experience).")
print("   → Apply RobustScaler (uses median and IQR – robust to outliers).")
print("   - Highly skewed distributions in damage/injury columns.")
print("   → Apply log1p transformation on skewed features before scaling.")
print("   - Missing values: Use median imputation (robust to outliers).")

print("\n• Categorical Features:")
print("   - Low cardinality features (e.g., Driver Sex, Weather Condition, Light Condition) → One-Hot Encoding.")
print("   - Medium cardinality (e.g., Vehicle Type, Primary Collision type, Driver's Action) → Use Embedding layers in the neural network.")
print("   - Very high missing rates in victim-related columns (Victim-2/Victim-3) → Consider dropping these columns.")
print("   - Inconsistent spelling in target (Accident Type) → Clean and standardize (as done in part d).")

print("\n• Columns to Drop (100% or near-100% missing):")
print("   → Driving License, Region, Zone, Exiting/entering, Contributory Action")

print("\n• Final Recommendation:")
print("   - Drop fully missing columns.")
print("   - Impute numerical with median, categorical with mode.")
print("   - Scale numerical with RobustScaler (after optional log transform on skewed ones).")
print("   - Encode categoricals appropriately for neural network.")
print("   - Use cleaned 3-class target variable.")

print("\n" + "="*80)
print("Summary statistics analysis for part (e) completed — CONSOLE OUTPUT ONLY!")
