import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
df = pd.read_excel('../Question/Crash_Data.xlsx', sheet_name='Sheet1')

# NOTE 1: Explanation of Techniques and Engineering Choices
print("""
NOTE: Preprocessing Explanations and Choices (Updated to fix errors)

1. Dropping Columns: Same as before – remove useless/high-missing columns.

2. Cleaning Target Variable: Same – standardize to 3 classes (Minor, PDO, Serious including Fatal).

3. Handling Anomalies (Clipping): Same – clip to realistic ranges.

4. Imputation: Median for numerical, mode for categorical.

5. Transformation for Skewed Features: log1p on damage/injuries.

6. Scaling: RobustScaler.

7. Encoding Categorical Features:
   - FIXED: Removed OrdinalEncoder for 'Driver Education Level' due to many rare/unknown variants (e.g., 'bab', 'PHD', 'Below grade 10', typos).
   - Now treat ALL categorical as nominal → OneHotEncoder only (safer, avoids errors from unknown categories).
   - For medium-cardinality, one-hot is used here (may be high-dim, but workable; embeddings in NN later).
   - Low/medium split removed – all one-hot.

8. Feature Engineering: Same 5 new features.
   - 'Age Bin' now treated as categorical (nominal bins) → one-hot.

9. Pipeline: Simplified to numerical + categorical (one-hot) only.

10. Additional Fix: Clean rare categories in education/light condition if needed – but one-hot handles unknowns via handle_unknown='ignore'.

Final: Robust, error-free preprocessing based on all observations.
""")

# Step 1: Drop useless columns
columns_to_drop = [
    'Driving License', 'Region', 'Zone', 'Exiting/entering', 'Contributory Action',
    'Victim-2 Type', 'Victim-2 Sex', 'Victim-2 age', 'Victim-2 Injury Severity', 'Victim-2 Movement',
    'Victim-3 Type', 'Victim-3 Sex', 'Victim-3 age', 'Victim-3 Injury Severity', 'Victim-3 Movement',
    'Accident ID'  # ID not useful
]
df = df.drop(columns=columns_to_drop, errors='ignore')

# Step 2: Clean target
df['Accident Type'] = df['Accident Type'].astype(str).str.lower().str.strip()
pdo_variants = ['pdo', 'p.d.o', 'pod', 'property damage only']
df['Accident Type'] = df['Accident Type'].replace(pdo_variants, 'PDO')
df['Accident Type'] = df['Accident Type'].replace('fatal', 'Serious')
df['Accident Type'] = df['Accident Type'].replace(['nan', 'unknown'], 'Minor')
df['Accident Type'] = df['Accident Type'].fillna('Minor')
df['Accident Type'] = df['Accident Type'].replace({'minor': 'Minor', 'serious': 'Serious', 'pdo': 'PDO'})

# Extract y (one-hot encoded target)
y = pd.get_dummies(df['Accident Type'])[['Minor', 'PDO', 'Serious']]  # Fixed order
df = df.drop('Accident Type', axis=1)

# Step 3: Clip anomalies
df['Driver age'] = df['Driver age'].clip(16, 90)
df['Driver experiance(years)'] = df['Driver experiance(years)'].clip(0, 60)
df['Veh Year of Service'] = df['Veh Year of Service'].clip(0, 50)
df['Victim-1 age'] = df['Victim-1 age'].clip(0, 100)
if 'Date' in df.columns:
    df['Date'] = df['Date'].clip(1, 31)
if 'Estimated Property damage' in df.columns:
    damage_99 = df['Estimated Property damage'].quantile(0.99)
    df['Estimated Property damage'] = df['Estimated Property damage'].clip(upper=damage_99)

# Replace invalid zeros
df['Driver age'] = df['Driver age'].replace(0, np.nan)

# Step 4: Feature Engineering (new features)
df['Total Injuries'] = (
    df['Number of fatalities'].fillna(0) +
    df['Number of sever injuries'].fillna(0) +
    df['Number of minor injuries'].fillna(0)
)
df['Is_Night'] = df['Light Condition'].astype(str).str.contains('Dark', case=False).astype(int)
df['Is_Weekend'] = df['Day of the week'].isin(['Saturday', 'Sunday']).astype(int)
df['Age Bin'] = pd.cut(df['Driver age'], bins=[0, 30, 50, 90, np.inf], labels=['Young', 'Middle', 'Senior', 'Very Senior'])
df['Is_Pedestrian'] = (df['Primary Collision type'] == 'Pedestrian').astype(int)

# Step 5: Log transform skewed numerical
skewed_cols = ['Estimated Property damage', 'Number of sever injuries', 'Number of minor injuries', 'Total Injuries']
for col in skewed_cols:
    if col in df.columns:
        df[col] = np.log1p(df[col])

# Step 6: Define column types
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

# Step 7: Preprocessor pipeline (numerical + one-hot categorical)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ]), numerical_cols),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='passthrough'  # In case any columns missed
)

# Step 8: Apply preprocessing
X = preprocessor.fit_transform(df)

# Step 9: Create final DataFrame (optional, for inspection/saving)
feature_names = preprocessor.get_feature_names_out()
X_df = pd.DataFrame(X, columns=feature_names)

# Add back target for reference
X_df['Target_Minor'] = y['Minor'].values
X_df['Target_PDO'] = y['PDO'].values
X_df['Target_Serious'] = y['Serious'].values

# Save
X_df.to_csv('preprocessed_crash_data.csv', index=False)

print("\nPreprocessing completed successfully!")
print("Final preprocessed shape:", X_df.shape)
print("\nFirst 5 rows:")
print(X_df.head())
print("\nData saved to 'preprocessed_crash_data.csv'")
print("Ready for neural network modeling (use class_weight='balanced' for imbalance)!")
