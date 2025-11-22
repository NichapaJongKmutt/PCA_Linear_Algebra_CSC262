import pandas as pd # for data handling
import numpy as np # for numerical operations
import matplotlib.pyplot as plt # for generating the visualization
from sklearn.preprocessing import StandardScaler # for data standardization
from sklearn.decomposition import PCA # for performing PCA

# --- Target Name Mapping (REQUIRED CHANGE) ---
# Define the mapping from numeric codes in the CSV to descriptive names
target_names_map = { # Example mapping; adjust according to actual data
    0: 'Fresh',
    1: 'Ripe',
    2: 'Overripe'
}

# --- 1. Load the Dataset ---
csv_file_name = 'Fruit_Quality.csv'
try:
    data = pd.read_csv(csv_file_name)
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'Fruit_Quality.csv' not found. Please ensure the file is in the same directory.")
    # In a notebook, you might comment out the exit() and generate the data first.
    # For a runnable script, keep exit() or similar error handling.
    exit()

# --- 2. Separate Features (X) and Target (y) ---
X = data.drop('Target', axis=1) # Features((all columns except 'Target'))
y = data['Target']              # Target (for coloring the plot) 1,2,3

if X.shape[1] < 2:
    print("Error: Dataset must have at least two features for PCA.")
    exit()

# --- 3. Standardize the Data (Crucial for PCA) ---
X_scaled = StandardScaler().fit_transform(X)

# --- 4. Apply PCA ---
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)

# Create a DataFrame for easy plotting
pca_df = pd.DataFrame(data = principal_components,
                      columns = ['Principal Component 1', 'Principal Component 2'])

# Add the target column back for visualization
final_df = pd.concat([pca_df, y], axis = 1)

# --- 5. Visualize the PCA Results (CORRECTED LOOP) ---
plt.figure(figsize=(10, 8))
plt.title('2 Component PCA of Fruit Quality Data', fontsize=16)
plt.xlabel('Principal Component 1', fontsize=14)
plt.ylabel('Principal Component 2', fontsize=14)
plt.grid(True)

# Get unique target values for legend creation
targets = final_df['Target'].unique()
# Generate a distinct colormap
colors = plt.cm.get_cmap('viridis', len(targets))

for i, target_code in enumerate(targets):
    # Get the descriptive name from the map
    descriptive_label = target_names_map.get(target_code, f'Unknown {target_code}')
    
    # Select all rows belonging to the current target code
    indices_to_plot = final_df['Target'] == target_code
    
    # Plot the subset
    plt.scatter(final_df.loc[indices_to_plot, 'Principal Component 1'],
                final_df.loc[indices_to_plot, 'Principal Component 2'],
                c=colors(i),
                s=50,
                label=descriptive_label) # <-- Uses the descriptive label

# Add a legend
plt.legend(loc='best', shadow=True, title='Fruit Type')

# Optional: Print the explained variance ratio
print("\nExplained Variance Ratio by the two components:")
print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")
print(f"Total Explained Variance: {pca.explained_variance_ratio_.sum():.4f}")

# Display the plot
plt.show()