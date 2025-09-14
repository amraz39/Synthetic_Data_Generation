import pandas as pd

# Load orig data
input_data_file = 'retail_dataset.csv'
backup_orig_data = pd.read_csv(input_data_file)

# Load synthetic data
synthetic_data_file = 'synthetic_retail_data_corrected.csv'
df_synthetic = pd.read_csv(synthetic_data_file)
df_original = backup_orig_data  # Assuming you backed up the original data

# Merge original and synthetic data based on CustomerID
merged_df = pd.merge(df_original, df_synthetic, on='CustomerID', how='inner')

import matplotlib.pyplot as plt

# Plot Age comparison
plt.figure(figsize=(10, 6))
plt.plot(merged_df['Age_x'], label='Original Age')
plt.plot(merged_df['Age_y'], label='Synthetic Age')
plt.xlabel('Customer ID')
plt.ylabel('Age')
plt.title('Age Comparison')
plt.legend()
plt.show()

# Plot Income comparison
plt.figure(figsize=(10, 6))
plt.plot(merged_df['Income_x'], label='Original Income')
plt.plot(merged_df['Income_y'], label='Synthetic Income')
plt.xlabel('Customer ID')
plt.ylabel('Income')
plt.title('Income Comparison')
plt.legend()
plt.show()