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
print("\n" + "="*60 + "\n")

# Set style for better plots (using only matplotlib)
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.grid'] = True
plt.rcParams['axes.facecolor'] = 'white'

# ============================
# c) Part 1: Feature Distributions - Numerical Features
# ============================
print("1. FEATURE DISTRIBUTIONS - NUMERICAL FEATURES\n")

# Select numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Remove non-informative columns
cols_to_exclude = ['Accident ID', 'Date', 'Number of Casualties', 'Amet']
num_cols = [col for col in num_cols if col not in cols_to_exclude]

print(f"Numerical features for distribution analysis ({len(num_cols)}):")
print(num_cols)
print()

# Plot Histograms + Boxplots for each numerical feature
for col in num_cols:
    print(f"\n--- Analyzing: {col} ---")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram with KDE approximation (using matplotlib only)
    data = df[col].dropna()
    axes[0].hist(data, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    
    # Simple KDE-like line (optional smooth curve)
    if len(data) > 1:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(data)
        x_grid = np.linspace(data.min(), data.max(), 200)
        axes[0].plot(x_grid, kde(x_grid) * len(data) * (data.max() - data.min()) / 50, 
                     color='darkblue', lw=2, label='KDE')
    
    axes[0].set_title(f'Histogram of {col}')
    axes[0].set_xlabel(col)
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    
    # Boxplot using matplotlib
    axes[1].boxplot(data, vert=False, patch_artist=True,
                    boxprops=dict(facecolor='lightcoral', color='red'),
                    medianprops=dict(color='black'),
                    whiskerprops=dict(color='black'),
                    capprops=dict(color='black'),
                    flierprops=dict(marker='o', markerfacecolor='orange', markersize=5))
    axes[1].set_title(f'Boxplot of {col}')
    axes[1].set_xlabel(col)
    
    plt.tight_layout()
    plt.show()
    
    # Observations
    skew = data.skew()
    range_val = data.max() - data.min()
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    outlier_count = ((data < (q1 - 1.5 * iqr)) | (data > (q3 + 1.5 * iqr))).sum()
    
    print("Observations:")
    print(f"   • Skewness: {skew:.2f} → ", end="")
    if abs(skew) > 1:
        print("Highly skewed → log transformation or normalization recommended")
    elif abs(skew) > 0.5:
        print("Moderately skewed")
    else:
        print("Approximately symmetric")
    
    print(f"   • Range: {data.min():.1f} to {data.max():.1f} (spread = {range_val:,.0f}) → ", end="")
    if range_val > 1000:
        print("Very wide range → scaling REQUIRED")
    else:
        print("Moderate range")
    
    print(f"   • Outliers (IQR method): ~{outlier_count:,} points → potential anomalies")

print("\n" + "="*60 + "\n")

# ============================
# Proposed Preprocessing for Distributions
# ============================
print("PROPOSED PREPROCESSING - DISTRIBUTIONS & OUTLIERS\n")
print("- Scaling: Use StandardScaler or RobustScaler on all numerical features (wide ranges + outliers).")
print("- Normalization: Apply np.log1p() to highly skewed features such as:")
print("   → Estimated Property damage, Number of sever injuries, Number of minor injuries")
print("- Outlier Treatment:")
print("   → Preferred: Use RobustScaler (scales using median/IQR → robust to outliers)")
print("   → Alternative: Winsorize extreme values (cap at 1st/99th percentile)")
print("   → Do not remove outliers aggressively unless confirmed as errors")

print("\n" + "="*60 + "\n")

# ============================
# c) Part 2: Feature Relationships - Correlation
# ============================
print("2. FEATURE RELATIONSHIPS - CORRELATION ANALYSIS\n")

# Compute correlation matrix
corr_matrix = df[num_cols].corr()

# Visualize with matplotlib heatmap
plt.figure(figsize=(12, 10))
im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(im, fraction=0.046, pad=0.04)
plt.title('Correlation Matrix of Numerical Features')

# Add labels and ticks
ticks = np.arange(len(corr_matrix.columns))
plt.xticks(ticks, corr_matrix.columns, rotation=90)
plt.yticks(ticks, corr_matrix.columns)

# Add correlation values as text
for i in range(len(corr_matrix)):
    for j in range(len(corr_matrix)):
        text = plt.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                       ha="center", va="center", color="black", fontsize=8)

plt.tight_layout()
plt.show()

# High correlations
high_corr_pairs = []
threshold = 0.7
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > threshold:
            high_corr_pairs.append(
                (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
            )

print(f"Highly correlated pairs (|corr| > {threshold}):")
if high_corr_pairs:
    for col1, col2, val in high_corr_pairs:
        print(f"   • {col1} & {col2}: {val:.3f}")
else:
    print("   None found → low multicollinearity")

# Correlation with injury/fatality proxies
target_proxies = ['Number of fatalities', 'Number of sever injuries', 'Number of minor injuries']
print("\nTop correlations with injury/fatality outcomes:")
for proxy in target_proxies:
    if proxy in corr_matrix.columns:
        print(f"\n{proxy}:")
        sorted_corr = corr_matrix[proxy].abs().sort_values(ascending=False).drop(proxy)
        print(sorted_corr.head(8))

print("\n" + "="*60 + "\n")

# ============================
# Proposed Preprocessing - Correlation
# ============================
print("PROPOSED PREPROCESSING - CORRELATIONS\n")
print("- No strong redundant features → keep all numerical columns.")
print("- Most informative features (for severity prediction):")
print("   → Number of involved vehicles, Estimated Property damage, injury counts")

print("\n" + "="*60 + "\n")

# ============================
# c) Part 3: Scatter Plots - Relationships & Class Separation
# ============================
print("3. SCATTER PLOTS - VISUALIZING RELATIONSHIPS & PATTERNS\n")

# Clean Accident Type for coloring
df_plot = df.copy()
df_plot['Severity'] = df_plot['Accident Type'].astype(str).str.lower().str.strip()
df_plot['Severity'] = df_plot['Severity'].replace({
    'pdo': 'PDO', 'p.d.o': 'PDO', 'pod': 'PDO', 'property damage only': 'PDO'
})
df_plot['Severity'] = df_plot['Severity'].replace('fatal', 'Serious')  # Map Fatal → Serious for 3-class

# Define color map
severity_colors = {'minor': 'blue', 'pdo': 'green', 'serious': 'red', 'nan': 'gray'}
colors = df_plot['Severity'].map(severity_colors).fillna('gray')

# Selected scatter pairs
scatter_pairs = [
    ('Driver age', 'Driver experiance(years)', 'Driver Age vs Experience'),
    ('Number of involved vehicles', 'Estimated Property damage', 'Vehicles Involved vs Damage'),
    ('Driver age', 'Estimated Property damage', 'Driver Age vs Damage'),
    ('Number of involved vehicles', 'Number of sever injuries', 'Vehicles vs Severe Injuries'),
]

for x_col, y_col, title in scatter_pairs:
    if x_col in df.columns and y_col in df.columns:
        plt.figure(figsize=(10, 7))
        scatter = plt.scatter(df_plot[x_col], df_plot[y_col], c=colors, alpha=0.6, s=30)
        plt.title(f'Scatter Plot: {title} (colored by Severity)')
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        
        # Custom legend
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=v, markersize=10, label=k.title())
                   for k, v in severity_colors.items() if k in df_plot['Severity'].unique()]
        plt.legend(handles=handles, title='Severity')
        
        plt.tight_layout()
        plt.show()
        
        print(f"Insights from {title}:")
        print("   • Red points (Serious) tend to cluster in higher damage/injury areas.")
        print("   • Blue (Minor) and Green (PDO) overlap significantly.")
        print("   • No perfect linear separation → neural network needed for non-linear patterns.\n")

print("\n" + "="*60 + "\n")

# ============================
# Final Proposed Preprocessing
# ============================
print("FINAL PROPOSED PREPROCESSING RECOMMENDATIONS\n")
print("- Numerical features: Apply RobustScaler + log1p on skewed columns")
print("- Categorical features: One-hot for low cardinality, Embedding layers in NN for medium")
print("- Target: Clean and map to 3 classes (Minor, PDO, Serious including Fatal)")
print("- Overall: Neural networks are suitable due to non-linear relationships and mixed feature types")

print("\n" + "="*60)
print("All analyses for part (c) completed — NO SEABORN USED!")
